"""UCS551 Phase 6 — train and compare NumPy-only scratch neural networks."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from run_phase4 import verify_frozen, load_training_part
from src.data_validation import file_hash, write_json
from src.feature_extraction import SVDPrefix, as_csr32
from src.dnn import DenseNeuralNetwork, gradient_check_suite, save_model, load_model
from src.optimizers import GradientDescent
from src.dnn_training import train_network, evaluate

ROOT = Path(__file__).resolve().parent
DEFAULTS = dict(seed=42, shuffle_seed=43, epochs=50, batch_size=128,
                hidden=[128,64,32], learning_rate=.01, threads=4,
                evaluation_batch_size=1024)
BASES = ("word_tfidf_unigram_bigram", "char_tfidf_3_5", "combined_tfidf")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True,allow_nan=False).encode()).hexdigest()


def verified_artifact(root, report, relative):
    entry = report["artifact_hashes"].get(relative)
    path = root/relative
    if not entry or not path.is_file() or file_hash(path) != entry["sha256"]:
        raise ValueError(f"Missing or changed upstream artifact: {relative}")
    return path


def validate_inputs(root, baseline_only=False):
    p3, paths = verify_frozen(root)
    p4 = read_json(root/"dataset/metadata/phase4_summary.json")
    p5 = read_json(root/"dataset/metadata/phase5_summary.json")
    rows = {p:p3["output_files"][p]["rows"] for p in paths}
    hashes = {p:p3["output_files"][p]["sha256"] for p in paths}
    labels = p4["label_order"]
    for report, expected_status in [(p4,"READY_FOR_TRADITIONAL_ML"),(p5,"READY_FOR_SCRATCH_DNN")]:
        if (report["status"] != expected_status or report.get("warnings") or
                report["input_sha256"] != hashes or report["input_rows"] != rows or
                report["label_order"] != labels):
            raise ValueError("Phase 4/5 must be ready, warning-free and use identical frozen data and labels.")
    if labels != sorted(p3["output_files"]["train"]["class_distribution"]):
        raise ValueError("Inconsistent label order")
    expected_mapping = {str(i):name for i,name in enumerate(labels)}
    mp = verified_artifact(root,p4,"models/phase4/label_mapping.json")
    if read_json(mp) != expected_mapping:
        raise ValueError("Changed Phase 4 label mapping")
    cfg = read_json(verified_artifact(root,p4,"models/phase4/config.json"))
    recipes = read_json(verified_artifact(root,p4,"models/phase4/feature_recipes.json"))
    if cfg != p4["config"] or recipes["sparse"] != p5["phase4_feature_recipe"]:
        raise ValueError("Inconsistent Phase 4/5 configuration")
    chosen = p4["best_dense"]
    base = chosen["base_id"]
    d = int(chosen["dimensions"])
    if recipes["dense"]["feature_id"] != base or recipes["dense"]["reduction"]["dimensions"] != d:
        raise ValueError("Inconsistent dense recipe")
    pipeline_path = verified_artifact(root,p4,"models/phase4/best_dense_pipeline.joblib")
    pipeline = joblib.load(pipeline_path)  # only verified local artifacts
    df = {}; x = {}; y = {}; files = {}
    for split in ("train","val"):
        df[split] = load_training_part(paths[split],p3["output_files"][split])
        xr = f"features/phase4/X_{split}_dense.npy"
        yr = f"features/phase4/y_{split}.npy"
        sr = f"features/phase4/{split}_rows.csv"
        x[split] = np.load(verified_artifact(root,p4,xr),allow_pickle=False)
        y[split] = np.load(verified_artifact(root,p4,yr),allow_pickle=False)
        side = pd.read_csv(verified_artifact(root,p4,sr),dtype={"article_id":str,"label":str})
        encoded = df[split].labels.map({name:i for i,name in enumerate(labels)}).to_numpy()
        if (x[split].shape != (rows[split],d) or x[split].dtype != np.float32 or
                not np.isfinite(x[split]).all() or y[split].shape != (rows[split],) or
                not np.issubdtype(y[split].dtype,np.integer) or
                not np.array_equal(y[split],encoded) or
                not np.array_equal(side.row_index,np.arange(rows[split])) or
                not np.array_equal(side.article_id,df[split].article_id) or
                not np.array_equal(side.label_id,encoded) or
                not np.array_equal(side.label,df[split].labels)):
            raise ValueError(f"Phase 4 array/row alignment failed: {split}")
        # Validate local pipeline consistency on a deterministic subset.
        idx = np.linspace(0,rows[split]-1,min(12,rows[split]),dtype=int)
        np.testing.assert_allclose(pipeline.transform(df[split].text.iloc[idx]),x[split][idx],rtol=3e-4,atol=2e-5)
        files[f"X_{split}"]=xr; files[f"y_{split}"]=yr; files[f"{split}_rows"]=sr
    if set(df["train"].article_id)&set(df["val"].article_id):
        raise ValueError("Unexpected train/validation article overlap")
    files["pipeline"]="models/phase4/best_dense_pipeline.joblib"
    ids = [base] if baseline_only else list(dict.fromkeys([base,*BASES]))
    base_paths = {}
    for rep in ids:
        if rep != base:
            base_paths[rep] = verified_artifact(root,p4,f"models/phase4/representations/{rep}.joblib")
    return dict(p4=p4,p5=p5,rows=rows,hashes=hashes,labels=labels,base=base,d=d,
                cfg=cfg,df=df,x=x,y=y,files=files,ids=ids,base_paths=base_paths)


def atomic_npy(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.save(stream,value,allow_pickle=False)
    temp.replace(path)


def file_manifest(root,paths):
    return {p.relative_to(root).as_posix():{"sha256":file_hash(p),"bytes":p.stat().st_size} for p in paths}


def load_representation(root, inputs, rep):
    if rep==inputs["base"]:
        return inputs["x"],dict(inputs["files"]),inputs["p4"]["svd_cumulative_explained_variance_selected"]
    d=inputs["d"]; cfg=inputs["cfg"]
    folder=root/"features/phase6"/f"{rep}__svd_{d}"
    folder.mkdir(parents=True,exist_ok=True)
    key=digest({"source":file_hash(inputs["base_paths"][rep]),"data":inputs["hashes"],
                "d":d,"max_rank":max(cfg["svd_dims"]),"seed":cfg["seed"],"n_iter":cfg["svd_n_iter"],
                "sklearn":version("scikit-learn"),"numpy":version("numpy")})
    manifest=folder/"manifest.json"
    if manifest.exists():
        m=read_json(manifest)
        if m["key"]==key and all((root/p).is_file() and file_hash(root/p)==v["sha256"] for p,v in m["hashes"].items()):
            arr={p:np.load(root/m["files"][f"X_{p}"],allow_pickle=False) for p in ("train","val")}
            return arr,m["files"],m["variance"]
    print(f"Preparing {rep}: train-only SVD, rank {d} ...",flush=True)
    estimator=joblib.load(inputs["base_paths"][rep])
    tr=as_csr32(estimator.transform(inputs["df"]["train"].text))
    reducer=SVDPrefix(n_components=d,max_rank=max(cfg["svd_dims"]),n_iter=cfg["svd_n_iter"],seed=cfg["seed"]).fit(tr)
    if reducer.actual_components_!=d:
        raise ValueError(f"{rep} cannot supply equal dimension {d}; cannot fairly compare")
    out={"train":reducer.transform(tr)}
    del tr
    va=as_csr32(estimator.transform(inputs["df"]["val"].text))
    out["val"]=reducer.transform(va)
    del va
    files={k:v for k,v in inputs["files"].items() if k not in ("X_train","X_val","pipeline")}
    produced=[]
    for part in ("train","val"):
        if out[part].shape!=(inputs["rows"][part],d) or not np.isfinite(out[part]).all():
            raise ValueError(f"Invalid ablation features: {rep}/{part}")
        path=folder/f"X_{part}.npy"
        atomic_npy(path,out[part]); produced.append(path)
        files[f"X_{part}"]=path.relative_to(root).as_posix()
    pipeline_path=folder/"feature_pipeline.joblib"
    temp=pipeline_path.with_suffix(".tmp")
    joblib.dump(Pipeline([("features",estimator),("reduce",reducer)]),temp,compress=3)
    temp.replace(pipeline_path);produced.append(pipeline_path)
    files["pipeline"]=pipeline_path.relative_to(root).as_posix()
    variance=float(reducer.svd_.explained_variance_ratio_[:d].sum())
    write_json(manifest,{"key":key,"files":files,"variance":variance,"hashes":file_manifest(root,produced)})
    return out,files,variance


def save_checkpoint(path, state, signature, rep):
    path.parent.mkdir(parents=True,exist_ok=True)
    info={k:v for k,v in state.items() if k not in ("current_state","best_state")}
    info.update(signature=signature,representation=rep)
    arrays={f"{kind}_{k}":v for kind,name in [("cur","current_state"),("best","best_state")] for k,v in state[name].items()}
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream,info=np.array(json.dumps(info,allow_nan=False)),**arrays)
    tmp.replace(path)


def read_checkpoint(path, signature, rep):
    with np.load(path,allow_pickle=False) as z:
        state=json.loads(str(z["info"].item()))
        if state.pop("signature")!=signature or state.pop("representation")!=rep:
            raise ValueError("Checkpoint signature mismatch; use --fresh for a clean run")
        for kind,name in [("cur","current_state"),("best","best_state")]:
            state[name]={k[len(kind)+1:]:z[k] for k in z.files if k.startswith(kind+"_")}
    return state


def make_plots(history, matrix, probs, y, labels, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    folder.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,metric,title in zip(axes,("loss","accuracy","macro_f1"),("Cross-entropy","Accuracy","Macro F1")):
        for split in ("train","validation"):
            ax.plot(history.epoch,history[f"{split}_{metric}"],label=split)
        ax.set(xlabel="Epoch",title=title);ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(folder/"learning_curves.png",dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,8))
    sns.heatmap(matrix,annot=True,fmt="d",cmap="Blues",xticklabels=labels,yticklabels=labels,ax=ax)
    ax.set(xlabel="Predicted category",ylabel="Reference category",title="Validation confusion matrix")
    fig.tight_layout();fig.savefig(folder/"confusion_matrix.png",dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,6))
    for i,label in enumerate(labels):
        fpr,tpr,_=roc_curve(y==i,probs[:,i])
        ax.plot(fpr,tpr,label=label,linewidth=1.2)
    ax.plot([0,1],[0,1],"--",color="gray");ax.set(xlabel="False positive rate",ylabel="True positive rate",title="Validation one-vs-rest ROC")
    ax.legend(fontsize=7,loc="lower right");fig.tight_layout();fig.savefig(folder/"roc_ovr.png",dpi=140);plt.close(fig)


def run_phase6(root=ROOT,config=None,baseline_only=False,fresh=False):
    root=Path(root).resolve(); cfg={**DEFAULTS,**(config or {})}
    if (any(int(cfg[k])<1 for k in ("epochs","batch_size","threads","evaluation_batch_size")) or
            len(cfg["hidden"])<1 or any(int(v)<1 for v in cfg["hidden"]) or
            not np.isfinite(cfg["learning_rate"]) or cfg["learning_rate"]<=0):
        raise ValueError("Invalid training configuration")
    started=time.perf_counter()
    with threadpool_limits(limits=int(cfg["threads"])):
        inp=validate_inputs(root,baseline_only)
        d=inp["d"]; labels=inp["labels"]; classes=len(labels)
        net_cfg={"layer_sizes":[d,*cfg["hidden"],classes],"activation_name":"relu","initializer":"he",
                 "seed":cfg["seed"],"dtype":"float32","input_scale":float(np.sqrt(d))}
        initial=DenseNeuralNetwork(**net_cfg)
        checks=gradient_check_suite()
        if not all(r["passed"] for r in checks):
            raise RuntimeError("Manual gradient checks failed; refusing to train.")
        phase4_artifacts={k:v["sha256"] for k,v in inp["p4"]["artifact_hashes"].items() if k.startswith(("features/","models/"))}
        signature=digest({"config":cfg,"network":net_cfg,"phase4_artifacts":phase4_artifacts,
                          "data":inp["hashes"],"phase5_signature":inp["p5"].get("run_signature"),
                          "runtime":{k:version(k) for k in ["numpy","scikit-learn","scipy"]},
                          "code":{p.name:file_hash(p) for p in [Path(__file__),*[
                              Path(__file__).parent/"src"/f"{name}.py" for name in ("dnn","dnn_training","optimizers")]]}})
        model_dir=root/"models/phase6"/signature
        metrics_dir=root/"results/metrics/phase6"/signature
        plot_dir=root/"results/plots/phase6"/signature
        ck_dir=root/"results/metrics/phase6_checkpoints"/signature
        report_path=root/"dataset/metadata/phase6_summary.json"
        for folder in (model_dir,metrics_dir,plot_dir):folder.mkdir(parents=True,exist_ok=True)
        write_json(report_path,{"status":"RUNNING","run_signature":signature,"input_rows":inp["rows"],"input_sha256":inp["hashes"],
                                "test_policy":"Only byte fingerprint checked. Test data not parsed or scored."})
        initial_path=model_dir/"initial_weights.npz"
        save_model(initial_path,initial,{"label_order":labels,"run_signature":signature})
        initial_hash=digest({k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in initial.parameters().items()})
        write_json(model_dir/"label_mapping.json",{str(i):l for i,l in enumerate(labels)})
        write_json(model_dir/"config.json",{"training":cfg,"network":net_cfg})
        pd.DataFrame(checks).to_csv(metrics_dir/"gradient_checks.csv",index=False)
        reports=[]; referenced=[]
        for rep in inp["ids"]:
            name=f"{rep}__svd_{d}"
            arrays,files,variance=load_representation(root,inp,rep)
            for split in ("train","val"):
                if (arrays[split].shape!=(inp["rows"][split],d) or arrays[split].dtype!=np.float32 or
                        not np.isfinite(arrays[split]).all()):
                    raise ValueError("Invalid dense array")
            print(f"Training {name}: {cfg['epochs']} epochs, {initial.parameter_count():,} parameters",flush=True)
            model=DenseNeuralNetwork(**net_cfg); model.load_state_dict(initial.state_dict())
            optimizer=GradientDescent(cfg["learning_rate"])
            checkpoint=ck_dir/name/"epoch_checkpoint.npz"
            # Include the actual feature file hashes, not just the upstream recipe.
            feature_hashes=file_manifest(root,[root/f for f in files.values()])
            rep_sig=digest({"run":signature,"features":feature_hashes})
            if fresh:checkpoint.unlink(missing_ok=True)
            resume=read_checkpoint(checkpoint,rep_sig,name) if checkpoint.exists() else None
            if resume:print(f"  Resuming after epoch {resume['history'][-1]['epoch']}",flush=True)
            def progress(row):
                print(f"  epoch {row['epoch']:3d} | train loss {row['train_loss']:.4f} | val loss {row['validation_loss']:.4f} | val Macro F1 {row['validation_macro_f1']:.5f}",flush=True)
            result=train_network(model,optimizer,arrays["train"],inp["y"]["train"],arrays["val"],inp["y"]["val"],
                                 epochs=cfg["epochs"],batch_size=cfg["batch_size"],shuffle_seed=cfg["shuffle_seed"],
                                 evaluation_batch_size=cfg["evaluation_batch_size"],resume=resume,
                                 checkpoint_callback=lambda state:save_checkpoint(checkpoint,state,rep_sig,name),progress=progress)
            best_epoch=result["best_epoch"]
            metadata={"label_order":labels,"representation":name,"feature_files":files,
                      "run_signature":signature,"feature_signature":rep_sig}
            final_path=model_dir/name/"final_weights.npz";best_path=model_dir/name/"best_weights.npz"
            save_model(final_path,model,{**metadata,"epoch":cfg["epochs"]},result["final_state"])
            save_model(best_path,model,{**metadata,"epoch":best_epoch},result["best_state"])
            best,_=load_model(best_path)
            val,cm,per_class,pred,probs=evaluate(best,arrays["val"],inp["y"]["val"],cfg["evaluation_batch_size"],True)
            train=evaluate(best,arrays["train"],inp["y"]["train"],cfg["evaluation_batch_size"])[0]
            val["roc_auc_ovr_macro"]=float(roc_auc_score(inp["y"]["val"],probs,multi_class="ovr",average="macro",labels=np.arange(classes)))
            md=metrics_dir/name;md.mkdir(parents=True,exist_ok=True)
            history=pd.DataFrame(result["history"]);history.to_csv(md/"training_history.csv",index=False)
            pd.DataFrame(cm,index=labels,columns=labels).to_csv(md/"confusion_matrix.csv",index_label="actual")
            pd.DataFrame({"label":labels,**per_class}).to_csv(md/"per_class_metrics.csv",index=False)
            label_arr=np.array(labels);y=inp["y"]["val"]
            pred_rows=pd.DataFrame({"article_id":inp["df"]["val"].article_id,"true_label":label_arr[y],
                                    "predicted_label":label_arr[pred],"confidence":probs.max(axis=1)})
            for i,label in enumerate(labels):pred_rows[f"prob_{label}"]=probs[:,i]
            pred_rows.to_csv(md/"validation_predictions.csv",index=False)
            last=result["history"][-1]
            row={"representation":name,"base_id":rep,"dimensions":d,
                 "phase4_primary":rep==inp["base"],"cumulative_explained_variance":variance,
                 "best_epoch":best_epoch,"parameter_count":initial.parameter_count(),
                 "parameter_updates":int(last["parameter_updates"]),
                 "training_update_seconds":last["cumulative_update_seconds"],
                 "validation_macro_f1":val["macro_f1"],"validation_accuracy":val["accuracy"],
                 "validation_loss":val["loss"],"validation_weighted_f1":val["weighted_f1"],
                 "validation_roc_auc_ovr_macro":val["roc_auc_ovr_macro"],
                 "train_macro_f1_at_best":train["macro_f1"],
                 "final_validation_macro_f1":last["validation_macro_f1"],
                 "final_validation_loss":last["validation_loss"],
                 "best_weights":best_path.relative_to(root).as_posix(),
                 "final_weights":final_path.relative_to(root).as_posix(),
                 "history":(md/"training_history.csv").relative_to(root).as_posix(),
                 "feature_files":files,"feature_artifact_hashes":feature_hashes,
                 "feature_signature":rep_sig}
            write_json(md/"validation_report.json",{"train":train,"validation":val,"summary":row})
            make_plots(history,cm,probs,y,labels,plot_dir/name)
            reports.append(row);referenced.extend(root/f for f in files.values())
        # Stable representation selection, without comparing against test.
        chosen=min(reports,key=lambda r:(-r["validation_macro_f1"],r["validation_loss"],r["representation"]))
        primary=next(r for r in reports if r["phase4_primary"])
        chart=pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,dict)} for r in reports])
        chart.to_csv(metrics_dir/"representation_comparison.csv",index=False)
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(10,4))
        ax.barh(chart.representation,chart.validation_macro_f1,color="#3182bd")
        ax.set(xlim=(0,1),xlabel="Validation Macro F1",title="Controlled scratch-DNN feature comparison")
        fig.tight_layout();fig.savefig(plot_dir/"representation_comparison.png",dpi=140);plt.close(fig)
        write_json(model_dir/"best_dnn.json",chosen)
        artifacts=file_manifest(root,list(dict.fromkeys([*referenced,*[p for folder in (model_dir,metrics_dir,plot_dir)
                                                                     for p in folder.rglob("*") if p.is_file()]])))
        report={"status":"BASELINE_READY_ABLATIONS_PENDING" if baseline_only else "READY_FOR_OPTIMIZER_COMPARISON",
                "run_signature":signature,"input_rows":inp["rows"],"input_sha256":inp["hashes"],
                "label_order":labels,"test_policy":"Only byte fingerprint checked. No test CSV parsing, transformation, predictions or metric computation.",
                "training_config":cfg,"network_config":net_cfg,"optimizer":"mini_batch_gradient_descent",
                "gradient_check_status":"PASS","gradient_checks":checks,"parameter_count":initial.parameter_count(),
                "initial_weights":initial_path.relative_to(root).as_posix(),"initial_parameter_sha256":initial_hash,
                "selection_metric":"Validation Macro F1; ties favor lower cross-entropy then stable representation ID; epoch ties favor earlier epoch.",
                "phase4_primary_baseline":primary,"best_dnn":chosen,"representation_experiments":reports,
                "phase5_reference_validation_macro_f1":inp["p5"].get("best_model",{}).get("validation_macro_f1"),
                "artifact_hashes":artifacts,"warnings":[],"elapsed_seconds_this_run":time.perf_counter()-started,
                "runtime":{"python":platform.python_version(),"packages":{k:version(k) for k in ["numpy","pandas","scipy","scikit-learn","joblib","threadpoolctl","matplotlib"]}},
                "limitations":["DNN parameters and backpropagation use only NumPy; sklearn is used for existing TF-IDF/SVD and ROC reporting.",
                    "One seed and fixed architecture, learning rate and epochs; no optimizer comparison or hyperparameter tuning yet.",
                    "Validation-selected scores are not independent final generalization estimates.",
                    "Source dataset manual annotation and provenance/license review from earlier phases remain separate."]}
        write_json(report_path,report)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=DEFAULTS["epochs"])
    parser.add_argument("--batch-size",type=int,default=DEFAULTS["batch_size"])
    parser.add_argument("--learning-rate",type=float,default=DEFAULTS["learning_rate"])
    parser.add_argument("--hidden",type=int,nargs="+",default=DEFAULTS["hidden"])
    parser.add_argument("--threads",type=int,default=DEFAULTS["threads"])
    parser.add_argument("--baseline-only",action="store_true",help="Run only the frozen Phase 4 primary representation")
    parser.add_argument("--fresh",action="store_true",help="Ignore matching epoch checkpoints")
    args=parser.parse_args()
    cfg={k:getattr(args,k) for k in ("epochs","batch_size","learning_rate","hidden","threads")}
    result=run_phase6(config=cfg,baseline_only=args.baseline_only,fresh=args.fresh)
    print(json.dumps({"status":result["status"],"gradient_check_status":result["gradient_check_status"],
                      "phase4_primary_baseline":{k:result["phase4_primary_baseline"][k] for k in ("representation","best_epoch","validation_macro_f1")},
                      "best_dnn":{k:result["best_dnn"][k] for k in ("representation","best_epoch","validation_macro_f1")},
                      "parameter_count":result["parameter_count"]},indent=2))
    print("Full report: dataset/metadata/phase6_summary.json")
