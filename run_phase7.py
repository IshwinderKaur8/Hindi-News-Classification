"""UCS551 Phase 7: controlled NumPy optimizer benchmark, validation only."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import platform
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from run_phase4 import verify_frozen, load_training_part
from run_phase6 import read_json, digest, file_manifest, verified_artifact, make_plots
from src.data_validation import file_hash, write_json
from src.dnn import DenseNeuralNetwork, load_model, save_model
from src.dnn_training import evaluate, train_network
from src.optimizer_algorithms import OPTIMIZER_IDS, make_optimizer, experiment_configs

ROOT=Path(__file__).resolve().parent
NAMES={"batch_gd":"Batch GD","sgd":"Stochastic GD","mini_batch_gd":"Mini-batch GD",
       "momentum":"Momentum","rmsprop":"RMSProp","adam":"Adam"}


def load_inputs(root):
    phase3,paths=verify_frozen(root)
    report_path=root/"dataset/metadata/phase6_summary.json"
    p6=read_json(report_path)
    rows={p:phase3["output_files"][p]["rows"] for p in paths}
    hashes={p:phase3["output_files"][p]["sha256"] for p in paths}
    labels=p6["label_order"]
    if (p6["status"]!="READY_FOR_OPTIMIZER_COMPARISON" or p6["gradient_check_status"]!="PASS"
        or p6.get("warnings") or p6["input_rows"]!=rows or p6["input_sha256"]!=hashes
        or labels!=sorted(phase3["output_files"]["train"]["class_distribution"])
        or len(p6["gradient_checks"])!=12 or not all(v["passed"] for v in p6["gradient_checks"])):
        raise ValueError("Phase 6 readiness, gradient, label or data fingerprint check failed.")
    candidates=p6["representation_experiments"]
    if len(candidates)<3 or min(candidates,key=lambda r:(-r["validation_macro_f1"],r["validation_loss"],r["representation"]))!=p6["best_dnn"]:
        raise ValueError("Inconsistent Phase 6 representation selection")
    selected=p6["best_dnn"]
    files=selected["feature_files"];source_hashes=selected["feature_artifact_hashes"]
    if set(files)!= {"X_train","X_val","y_train","y_val","train_rows","val_rows","pipeline"}:
        raise ValueError("Unexpected Phase 6 feature references")
    for name in files.values():
        verified_artifact(root,p6,name)
        if source_hashes[name]["sha256"]!=p6["artifact_hashes"][name]["sha256"]:
            raise ValueError("Feature artifact manifest mismatch")
    initial_path=verified_artifact(root,p6,p6["initial_weights"])
    initial,meta=load_model(initial_path)
    expected=DenseNeuralNetwork(**p6["network_config"])
    if (initial.config()!=expected.config() or initial.parameter_count()!=p6["parameter_count"]
        or initial.layer_sizes[0]!=selected["dimensions"] or initial.layer_sizes[-1]!=len(labels)
        or meta["label_order"]!=labels or meta["run_signature"]!=p6["run_signature"]):
        raise ValueError("Initial architecture or label mapping mismatch")
    param_hash=digest({k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in initial.parameters().items()})
    if param_hash!=p6["initial_parameter_sha256"]:
        raise ValueError("Initial parameter fingerprint mismatch")
    x={};y={};ids={}
    for split in ("train","val"):
        df=load_training_part(paths[split],phase3["output_files"][split])
        side=pd.read_csv(root/files[f"{split}_rows"],dtype={"article_id":str,"label":str})
        x[split]=np.load(root/files[f"X_{split}"],allow_pickle=False)
        y[split]=np.load(root/files[f"y_{split}"],allow_pickle=False)
        encoded=df.labels.map({s:i for i,s in enumerate(labels)}).to_numpy()
        if (x[split].shape!=(rows[split],initial.layer_sizes[0]) or x[split].dtype!=initial.dtype
            or not np.isfinite(x[split]).all() or y[split].shape!=(rows[split],)
            or not np.issubdtype(y[split].dtype,np.integer) or not np.array_equal(y[split],encoded)
            or not np.array_equal(side.row_index,np.arange(rows[split]))
            or not np.array_equal(side.article_id,df.article_id)
            or not np.array_equal(side.label_id,encoded)
            or not np.array_equal(side.label,df.labels)):
            raise ValueError(f"Feature/label alignment failure: {split}")
        ids[split]=df.article_id.to_numpy()
        # Only verified local joblib files are deserialized.
        if split=="train":pipeline=joblib.load(root/files["pipeline"])
        idx=np.linspace(0,rows[split]-1,min(12,rows[split]),dtype=int)
        np.testing.assert_allclose(pipeline.transform(df.text.iloc[idx]),x[split][idx],rtol=3e-4,atol=2e-5)
    if set(ids["train"])&set(ids["val"]):raise ValueError("Train/validation overlap")
    # Validate the reference checkpoint and its reported metric before benchmarking.
    best_path=verified_artifact(root,p6,selected["best_weights"])
    ref,ref_meta=load_model(best_path)
    if ref.config()!=initial.config() or ref_meta["label_order"]!=labels or ref_meta["representation"]!=selected["representation"]:
        raise ValueError("Phase 6 best checkpoint metadata mismatch")
    reference=evaluate(ref,x["val"],y["val"],p6["training_config"]["evaluation_batch_size"])[0]
    if abs(reference["macro_f1"]-selected["validation_macro_f1"])>1e-5:
        raise ValueError("Phase 6 validation score cannot be reproduced from the saved checkpoint")
    return dict(p6=p6,p6_hash=file_hash(report_path),selected=selected,rows=rows,hashes=hashes,
                labels=labels,initial=initial,initial_path=initial_path,parameter_hash=param_hash,
                x=x,y=y,ids=ids,files=files,feature_hashes=source_hashes)


def save_optimizer_checkpoint(path,state,signature,optimizer_id):
    """Atomic NPZ; moment arrays are separate from JSON, no pickle."""
    path.parent.mkdir(parents=True,exist_ok=True)
    info={k:v for k,v in state.items() if k not in ("current_state","best_state","optimizer_state")}
    optimizer_state=dict(state["optimizer_state"])
    buffers=optimizer_state.pop("buffers",None)
    arrays={f"{prefix}__{k}":v for prefix,key in (("cur","current_state"),("best","best_state"))
            for k,v in state[key].items()}
    if buffers is not None:
        optimizer_state["buffer_names"]=list(buffers)
        for name,buff in buffers.items():
            for k,v in buff.items():arrays[f"opt__{name}__{k}"]=v
    info.update(optimizer_state=optimizer_state,signature=signature,optimizer_id=optimizer_id)
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:np.savez_compressed(f,info=np.array(json.dumps(info,allow_nan=False)),**arrays)
    tmp.replace(path)


def load_optimizer_checkpoint(path,signature,optimizer_id):
    with np.load(path,allow_pickle=False) as z:
        s=json.loads(str(z["info"].item()))
        if s.pop("signature")!=signature or s.pop("optimizer_id")!=optimizer_id:
            raise ValueError("Checkpoint mismatch; use --fresh for a clean run")
        for prefix,key in (("cur","current_state"),("best","best_state")):
            s[key]={k.split("__",1)[1]:z[k] for k in z.files if k.startswith(prefix+"__")}
        state=s["optimizer_state"]
        if "buffer_names" in state:
            state["buffers"]={name:{} for name in state.pop("buffer_names")}
            for key in z.files:
                if key.startswith("opt__"):
                    _,buf,param=key.split("__",2);state["buffers"][buf][param]=z[key]
    return s


def stability(history,target,baseline_target):
    """Epoch-level diagnostics, not stochastic variance across independent seeds."""
    epochs=history.loc[history.epoch>0]
    loss=history.validation_loss.to_numpy()
    tail=epochs.tail(min(10,len(epochs))).validation_loss.to_numpy()
    stats={"validation_loss_increase_epochs":int(np.sum(np.diff(loss)>1e-8)),
           "validation_loss_mean_absolute_epoch_change":float(np.abs(np.diff(loss)).mean()),
           "validation_loss_tail_std":float(tail.std()),
           "validation_macro_f1_tail_std":float(epochs.tail(min(10,len(epochs))).validation_macro_f1.std(ddof=0))}
    for name,threshold in (("target",target),("phase6_baseline",baseline_target)):
        hits=history.loc[history.validation_macro_f1>=threshold]
        stats.update({f"first_epoch_at_{name}":None if hits.empty else int(hits.iloc[0].epoch),
                      f"updates_at_{name}":None if hits.empty else int(hits.iloc[0].parameter_updates),
                      f"update_seconds_at_{name}":None if hits.empty else float(hits.iloc[0].cumulative_update_seconds)})
    return stats


def comparison_plots(histories,rows,target,folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for ax,x,y,title in [(axes[0,0],"epoch","train_loss","Training cross-entropy by epoch"),
                         (axes[0,1],"epoch","validation_loss","Validation cross-entropy by epoch"),
                         (axes[1,0],"epoch","validation_macro_f1","Validation Macro F1 by epoch"),
                         (axes[1,1],"epoch","validation_accuracy","Validation accuracy by epoch")]:
        for name,h in histories.items():ax.plot(h[x],h[y],label=NAMES[name])
        ax.set(xlabel="Epoch",title=title);ax.grid(alpha=.2)
    axes[1,0].axhline(target,color="gray",ls="--",lw=1);axes[0,0].legend(fontsize=8)
    fig.tight_layout();fig.savefig(folder/"optimizer_learning_curves.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for ax,x,title in [(axes[0],"parameter_updates","Convergence by parameter updates"),
                       (axes[1],"cumulative_update_seconds","Convergence by update time")]:
        for name,h in histories.items():
            h=h.loc[h.epoch>0]
            ax.plot(h[x],h.validation_macro_f1,label=NAMES[name])
        ax.set(xscale="log",xlabel=x.replace("_"," "),ylabel="Validation Macro F1",title=title)
        ax.axhline(target,color="gray",ls="--",lw=1);ax.grid(alpha=.2)
    axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(folder/"convergence_budgets.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,5))
    names=[NAMES[r["optimizer"]] for r in rows]
    for ax,key,title in [(axes[0],"validation_macro_f1","Best validation Macro F1"),
                         (axes[1],"training_update_seconds","Total update time (s)"),
                         (axes[2],"parameter_updates","Total updates")]:
        ax.barh(names,[r[key] for r in rows],color="#2c7fb8");ax.invert_yaxis()
        ax.set_title(title)
        if key=="validation_macro_f1":ax.set_xlim(0,1)
        else:ax.set_xscale("log")
    fig.tight_layout();fig.savefig(folder/"optimizer_comparison.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    ax.barh(names,[r["validation_loss_tail_std"] for r in rows],color="#41ab5d")
    ax.invert_yaxis();ax.set(xlabel="Population SD of last 10 validation losses",title="Late-training loss variability")
    fig.tight_layout();fig.savefig(folder/"stability_comparison.png",dpi=150);plt.close(fig)


def run_phase7(root=ROOT,epochs=None,threads=None,common_lr=None,target=.9,fresh=False):
    root=Path(root).resolve();started=time.perf_counter()
    if (epochs is not None and epochs<1) or (threads is not None and threads<1) or not 0<target<=1 or (
        common_lr is not None and (not np.isfinite(common_lr) or common_lr<=0)):
        raise ValueError("Invalid comparison configuration")
    # Verify preexisting Phase 6 model and arrays before using them.
    with threadpool_limits(limits=threads or 4):
        inp=load_inputs(root)
    base=inp["p6"]["training_config"]
    cfg={"epochs":base["epochs"] if epochs is None else epochs,
         "threads":base["threads"] if threads is None else threads,
         "shuffle_seed":base["shuffle_seed"],"evaluation_batch_size":base["evaluation_batch_size"],
         "mini_batch_size":base["batch_size"],"common_learning_rate":common_lr,
         "target_macro_f1":float(target),"budget":"equal epochs / example presentations"}
    specs=experiment_configs(inp["rows"]["train"],cfg["mini_batch_size"],base["learning_rate"],common_lr)
    source=Path(__file__).parent
    signature=digest({"phase6_summary_sha256":inp["p6_hash"],"feature_hashes":inp["feature_hashes"],
                      "initial_parameter_sha256":inp["parameter_hash"],"config":cfg,"specs":specs,
                      "versions":{k:version(k) for k in ["numpy","scikit-learn","scipy","threadpoolctl"]},
                      "code":{p.name:file_hash(p) for p in [Path(__file__),*[source/"src"/(n+".py") for n in
                              ("dnn","dnn_training","optimizers","optimizer_algorithms")]]}})
    models=root/"models/phase7"/signature;metrics=root/"results/metrics/phase7"/signature
    plots=root/"results/plots/phase7"/signature;checkpoints=root/"results/metrics/phase7_checkpoints"/signature
    for folder in (models,metrics,plots):folder.mkdir(parents=True,exist_ok=True)
    summary_path=root/"dataset/metadata/phase7_summary.json"
    base_report={"run_signature":signature,"phase6_run_signature":inp["p6"]["run_signature"],
                 "phase6_summary_sha256":inp["p6_hash"],"input_rows":inp["rows"],"input_sha256":inp["hashes"],
                 "label_order":inp["labels"],"network_config":inp["initial"].config(),
                 "parameter_count":inp["initial"].parameter_count(),"training_config":cfg,
                 "representation":inp["selected"]["representation"],"feature_files":inp["files"],
                 "feature_artifact_hashes":inp["feature_hashes"],
                 "initial_weights":inp["p6"]["initial_weights"],"initial_parameter_sha256":inp["parameter_hash"],
                 "optimizer_configs":specs,"test_policy":"Only byte fingerprint checked. Test CSV is not parsed, transformed or scored.",
                 "phase6_reference_validation_macro_f1":inp["selected"]["validation_macro_f1"],
                 "phase5_reference_validation_macro_f1":inp["p6"].get("phase5_reference_validation_macro_f1")}
    write_json(summary_path,{"status":"RUNNING",**base_report})
    write_json(models/"config.json",base_report)
    write_json(models/"label_mapping.json",{str(i):label for i,label in enumerate(inp["labels"])})
    results=[];histories={};n=inp["rows"]["train"];labels=inp["labels"]
    x=inp["x"];y=inp["y"]
    # Run long single-example SGD last, leaving five complete model artifacts if interrupted.
    order=sorted(specs,key=lambda s:s["optimizer"]=="sgd")
    with threadpool_limits(limits=cfg["threads"]):
        for spec in order:
            opt_id=spec["optimizer"];batch=spec["batch_size"]
            print(f"\n{NAMES[opt_id]}: lr={spec['learning_rate']}, batch={batch}, epochs={cfg['epochs']}, expected updates={cfg['epochs']*math.ceil(n/batch):,}",flush=True)
            model=DenseNeuralNetwork(**inp["initial"].config())
            model.load_state_dict(inp["initial"].state_dict())
            optimizer=make_optimizer(opt_id,spec["learning_rate"],**spec["hyperparameters"])
            cp=checkpoints/opt_id/"epoch_checkpoint.npz"
            if fresh:cp.unlink(missing_ok=True)
            resume=load_optimizer_checkpoint(cp,signature,opt_id) if cp.exists() else None
            if resume:print(f"  Resuming after epoch {resume['history'][-1]['epoch']}",flush=True)
            def progress(row):
                print(f"  epoch {row['epoch']:3d} | updates {row['parameter_updates']:>8,} | train loss {row['train_loss']:.5f} | val loss {row['validation_loss']:.5f} | val Macro F1 {row['validation_macro_f1']:.5f}",flush=True)
            try:
                out=train_network(model,optimizer,x["train"],y["train"],x["val"],y["val"],
                                  epochs=cfg["epochs"],batch_size=batch,shuffle_seed=cfg["shuffle_seed"],
                                  evaluation_batch_size=cfg["evaluation_batch_size"],resume=resume,progress=progress,
                                  checkpoint_callback=lambda s:save_optimizer_checkpoint(cp,s,signature,opt_id))
            except FloatingPointError as error:
                write_json(summary_path,{"status":"REVIEW_REQUIRED",**base_report,"completed_optimizers":results,
                                         "failed_optimizer":opt_id,"error":str(error),
                                         "warnings":["Nonfinite training; no best optimizer selected."]})
                raise
            h=pd.DataFrame(out["history"]);histories[opt_id]=h
            expected_updates=np.arange(cfg["epochs"]+1)*math.ceil(n/batch)
            if not np.array_equal(h.parameter_updates,expected_updates) or not np.array_equal(h.epoch,np.arange(cfg["epochs"]+1)):
                raise ValueError(f"Epoch or update budget mismatch for {opt_id}")
            mdir=models/opt_id;mdir.mkdir(parents=True,exist_ok=True)
            best_path=mdir/"best_weights.npz";final_path=mdir/"final_weights.npz"
            metadata={"label_order":labels,"representation":inp["selected"]["representation"],"feature_files":inp["files"],
                      "run_signature":signature,"optimizer_config":spec,"initial_parameter_sha256":inp["parameter_hash"]}
            save_model(best_path,model,{**metadata,"epoch":out["best_epoch"]},out["best_state"])
            save_model(final_path,model,{**metadata,"epoch":cfg["epochs"]},out["final_state"])
            best,_=load_model(best_path)
            tr=evaluate(best,x["train"],y["train"],cfg["evaluation_batch_size"])[0]
            va,cm,per_class,pred,probs=evaluate(best,x["val"],y["val"],cfg["evaluation_batch_size"],True)
            va["roc_auc_ovr_macro"]=float(roc_auc_score(y["val"],probs,multi_class="ovr",average="macro",labels=np.arange(len(labels))))
            md=metrics/opt_id;md.mkdir(parents=True,exist_ok=True)
            h.to_csv(md/"training_history.csv",index=False)
            pd.DataFrame(cm,index=labels,columns=labels).to_csv(md/"confusion_matrix.csv",index_label="actual")
            pd.DataFrame({"label":labels,**per_class}).to_csv(md/"per_class_metrics.csv",index=False)
            la=np.array(labels)
            pred_rows=pd.DataFrame({"article_id":inp["ids"]["val"],"true_label":la[y["val"]],
                                    "predicted_label":la[pred],"confidence":probs.max(1)})
            for i,label in enumerate(labels):pred_rows[f"prob_{label}"]=probs[:,i]
            pred_rows.to_csv(md/"validation_predictions.csv",index=False)
            final=h.iloc[-1];best_row=h.iloc[out["best_epoch"]]
            eval_time=float(h.train_evaluation_seconds.sum()+h.validation_evaluation_seconds.sum())
            row={**spec,"optimizer_name":NAMES[opt_id],"epochs":cfg["epochs"],"examples_seen":n*cfg["epochs"],
                 "parameter_updates":int(final.parameter_updates),"best_epoch":int(out["best_epoch"]),
                 "updates_at_best":int(best_row.parameter_updates),"training_update_seconds":float(final.cumulative_update_seconds),
                 "monitoring_seconds":eval_time,"training_plus_monitoring_seconds":float(final.cumulative_update_seconds)+eval_time,
                 "training_update_seconds_at_best":float(best_row.cumulative_update_seconds),
                 **{f"validation_{k}":v for k,v in va.items()},
                 "train_loss_at_best":tr["loss"],"train_accuracy_at_best":tr["accuracy"],"train_macro_f1_at_best":tr["macro_f1"],
                 "final_train_loss":float(final.train_loss),"final_validation_loss":float(final.validation_loss),
                 "final_validation_accuracy":float(final.validation_accuracy),"final_validation_macro_f1":float(final.validation_macro_f1),
                 **stability(h,target,inp["selected"]["validation_macro_f1"]),
                 "best_weights":best_path.relative_to(root).as_posix(),"final_weights":final_path.relative_to(root).as_posix(),
                 "history":(md/"training_history.csv").relative_to(root).as_posix()}
            write_json(md/"validation_report.json",{"train":tr,"validation":va,"summary":row})
            make_plots(h,cm,probs,y["val"],labels,plots/opt_id)
            results.append(row)
            write_json(summary_path,{"status":"RUNNING",**base_report,"completed_optimizers":results})
    results.sort(key=lambda r:OPTIMIZER_IDS.index(r["optimizer"]))
    chosen=min(results,key=lambda r:(-r["validation_macro_f1"],r["validation_loss"],r["optimizer"]))
    mini=next(r for r in results if r["optimizer"]=="mini_batch_gd")
    parity={"comparable":cfg["epochs"]==base["epochs"] and mini["learning_rate"]==base["learning_rate"],
            "phase6_macro_f1":inp["selected"]["validation_macro_f1"],"phase7_macro_f1":mini["validation_macro_f1"],
            "difference":mini["validation_macro_f1"]-inp["selected"]["validation_macro_f1"]}
    warnings=[]
    if parity["comparable"] and abs(parity["difference"])>0.005:
        warnings.append("Mini-batch GD differs from the Phase 6 baseline by more than 0.005 Macro F1; investigate numerical environment.")
    table=pd.DataFrame([{**{k:v for k,v in r.items() if k!="hyperparameters"},
                         "hyperparameters":json.dumps(r["hyperparameters"],sort_keys=True)} for r in results])
    table.to_csv(metrics/"optimizer_comparison.csv",index=False)
    pd.concat([h.assign(optimizer=k) for k,h in histories.items()],ignore_index=True).to_csv(metrics/"all_learning_curves.csv",index=False)
    comparison_plots(histories,results,target,plots)
    write_json(models/"best_optimizer.json",chosen)
    manifest=file_manifest(root,list(dict.fromkeys([*[root/p for p in inp["files"].values()],inp["initial_path"],
                      *[p for folder in (models,metrics,plots) for p in folder.rglob("*") if p.is_file()]])))
    report={"status":"REVIEW_REQUIRED" if warnings else "READY_FOR_HYPERPARAMETER_TUNING",**base_report,
            "optimizer_experiments":results,"best_optimizer":chosen,"baseline_reproduction":parity,
            "selection_metric":"Validation Macro F1, then lowest validation loss, then stable optimizer ID; earlier epoch wins complete epoch ties.",
            "artifact_hashes":manifest,"warnings":warnings,"elapsed_seconds_this_run":time.perf_counter()-started,
            "runtime":{"python":platform.python_version(),"packages":{k:version(k) for k in ["numpy","pandas","scikit-learn","scipy","threadpoolctl","matplotlib"]}},
            "limitations":["One seed and equal data passes, not equal parameter updates or wall-clock budgets.",
                "Learning rates are predeclared by optimizer unless common learning rate is explicitly selected; comparisons are of these configurations, not isolated optimizer rules.",
                "Timing measures update-loop time and separate evaluation time; checkpointing, I/O and plotting are excluded from these totals.",
                "Stability is within-run epoch-level variability; no across-seed uncertainty is estimated.",
                "Selection uses validation only; the independent test remains sealed. Hyperparameter tuning and regularization are deferred.",
                "Annotation and licensing review remain separate."]}
    write_json(summary_path,report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs",type=int,help="Override Phase 6 epoch count for every optimizer")
    p.add_argument("--threads",type=int,help="Override BLAS threads for every optimizer")
    p.add_argument("--common-learning-rate",type=float,help="Optional same learning rate for all six")
    p.add_argument("--target-f1",type=float,default=.9,help="Convergence target (validation Macro F1)")
    p.add_argument("--fresh",action="store_true",help="Restart matching epoch checkpoints")
    a=p.parse_args()
    r=run_phase7(epochs=a.epochs,threads=a.threads,common_lr=a.common_learning_rate,target=a.target_f1,fresh=a.fresh)
    best=r["best_optimizer"]
    print(json.dumps({"status":r["status"],"best_optimizer":{k:best[k] for k in ("optimizer","best_epoch","validation_macro_f1","validation_accuracy","training_update_seconds","parameter_updates")},
                      "baseline_reproduction":r["baseline_reproduction"]},indent=2))
    print("Full report: dataset/metadata/phase7_summary.json")
