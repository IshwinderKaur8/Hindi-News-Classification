"""UCS551 Phase 9: frozen, independent-test evaluation. No training or tuning."""
from __future__ import annotations
import argparse
import gc
import json
import platform
import time
from pathlib import Path
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn import config_context
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from run_phase4 import verify_frozen,load_training_part
from run_phase5 import validate_inputs as validate_phase5
from run_phase6 import read_json,digest,verified_artifact,file_manifest
from run_phase8 import load_inputs as load_phase8_inputs,retry_locked,json_save,csv_save
from src.data_validation import file_hash
from src.feature_extraction import as_csr32
from src.dnn import load_model
from src.ml_models import MODEL_IDS,MODEL_NAMES
from src.optimizer_algorithms import OPTIMIZER_IDS
from src.tuning_search import winner
from src.final_evaluation import (evaluate_scores,infer_classifier,infer_dnn,zero_rows,prediction_table,
                                  error_tables,paired_stratified_bootstrap)
ROOT=Path(__file__).resolve().parent


def candidate_manifest(root,inp,p4,p5,p8):
    """Source candidates only from finished upstream summaries, never from test metrics."""
    p6=inp["p6"];p7=inp["p7"];labels=inp["labels"]
    candidates=[];artifacts={}
    def verify(report,rel):
        # Verify repeated pipeline references only once, while checking all manifests agree.
        entry=report["artifact_hashes"].get(rel)
        if entry is None:raise ValueError(f"Unlisted artifact: {rel}")
        if rel in artifacts:
            if entry!=artifacts[rel]:raise ValueError(f"Conflicting artifact manifest: {rel}")
        else:
            verified_artifact(root,report,rel);artifacts[rel]=entry
        return rel
    sparse_pipe=verify(p4,"models/phase4/best_sparse_pipeline.joblib")
    sparse_val=verify(p4,"features/phase4/X_val_sparse.npz")
    for r in p5["models"]:
        candidates.append({"model_id":"ml_"+r["model_id"],"name":r["model_name"],"family":"traditional_ml",
                           "group":"traditional_ml","source_phase":5,"source_run_signature":p5["run_signature"],
                           "model_path":verify(p5,r["model_path"]),"pipeline_path":sparse_pipe,"validation_matrix":sparse_val,
                           "feature_representation":p4["best_sparse"]["representation"],
                           "feature_dimensions":p5["phase4_sparse_dimensions"],"validation_macro_f1":r["validation_macro_f1"],
                           "validation_accuracy":r["validation_accuracy"],"training_model_seconds":r["classifier_fit_seconds"],
                           "training_seconds_basis":"classifier fit only; feature fitting and CV excluded",
                           "score_kind":r["score_kind"],"parameters":r["selected_params"],"best_epoch":None,
                           "parameter_count":None})
    def dnn(report,row,phase,id,name,group,files,representation,best_epoch,config):
        path=verify(report,row["best_weights"])
        pipeline=verify(report,files["pipeline"])
        val=verify(report,files["X_val"])
        candidates.append({"model_id":id,"name":name,"family":"scratch_dnn","group":group,
                           "source_phase":phase,"source_run_signature":report["run_signature"],"model_path":path,
                           "pipeline_path":pipeline,"validation_matrix":val,"feature_representation":representation,
                           "feature_dimensions":inp["initial"].layer_sizes[0],"validation_macro_f1":row["validation_macro_f1"],
                           "validation_accuracy":row["validation_accuracy"],"training_model_seconds":row["training_update_seconds"],
                           "training_seconds_basis":"parameter-update loop across reported budget; feature fit/monitoring/search excluded",
                           "score_kind":"predict_proba","parameters":config,"best_epoch":best_epoch,
                           "parameter_count":row.get("parameter_count",report.get("parameter_count"))})
    for r in p6["representation_experiments"]:
        names={"word_tfidf_unigram_bigram":"Word TF-IDF","char_tfidf_3_5":"Character TF-IDF","combined_tfidf":"Combined TF-IDF"}
        dnn(p6,r,6,"dnn_feature_"+r["representation"],"DNN · "+names.get(r["base_id"],r["base_id"]),
            "representation",r["feature_files"],r["representation"],r["best_epoch"],p6["network_config"])
        candidates[-1]["feature_dimensions"]=r["dimensions"]
    for r in p7["optimizer_experiments"]:
        dnn(p7,r,7,"dnn_opt_"+r["optimizer"],"DNN · "+r["optimizer_name"],"optimizer",
            p7["feature_files"],p7["representation"],r["best_epoch"],
            {"network":p7["network_config"],"optimizer":r["optimizer"],"learning_rate":r["learning_rate"],
             "batch_size":r["batch_size"],"hyperparameters":r["hyperparameters"]})
    for r in p8["regularization_experiments"]:
        dnn(p8,r,8,"dnn_reg_"+r["trial_id"],"DNN · "+r["trial_id"].replace("_"," "),"regularization",
            p8["feature_files"],p8["representation"],r["best_epoch"],
            {"spec":r["spec"],"regularization":r["regularization"],"epochs_run":r["epochs_run"],
             "reused_from_trial":r.get("reused_from_trial")})
    if len({r["model_id"] for r in candidates})!=len(candidates):raise ValueError("Duplicate evaluation IDs")
    primary_ml="ml_"+p5["best_model"]["model_id"]
    optimized="dnn_reg_"+p8["best_dnn"]["trial_id"]
    # Phase 8 winner remains the principal final DNN. If an earlier candidate is stronger on
    # validation (e.g. shortened tuning), deployment selection can still prefer it.
    candidates_by_id={r["model_id"]:r for r in candidates}
    primary_dnn=min((r for r in candidates if r["family"]=="scratch_dnn"),
                    key=lambda r:(-r["validation_macro_f1"],r["model_id"]!=optimized,r["model_id"]))["model_id"]
    champion=min((candidates_by_id[primary_ml],candidates_by_id[primary_dnn]),
                 key=lambda r:(-r["validation_macro_f1"],r["model_id"]))["model_id"]
    return candidates,artifacts,primary_ml,primary_dnn,optimized,champion


def preflight(root,threads):
    """Read earlier validation data/artifacts only. Test bytes are hashed, not parsed."""
    inp=load_phase8_inputs(root)
    p3,p4,_,recipe,_,labels,train,val=validate_phase5(root)
    p5=read_json(root/"dataset/metadata/phase5_summary.json")
    p8=read_json(root/"dataset/metadata/phase8_summary.json")
    for p,status in [(p5,"READY_FOR_SCRATCH_DNN"),(p8,"READY_FOR_FINAL_EVALUATION")]:
        if (p["status"]!=status or p.get("warnings") or p["input_sha256"]!=inp["hashes"]
                or p["input_rows"]!=inp["rows"] or p["label_order"]!=labels):
            raise ValueError("Earlier phase readiness, rows, labels or fingerprints differ")
    if p5["phase4_feature_recipe"]!=recipe or not p5["models"] or set(r["model_id"] for r in p5["models"])!=set(MODEL_IDS) or len(p5["models"])!=6:
        raise ValueError("Phase 5 six-model recipe mismatch")
    if min(p5["models"],key=lambda r:(-r["validation_macro_f1"],-r["cv_macro_f1_mean"],r["model_id"]))!=p5["best_model"]:
        raise ValueError("Inconsistent Phase 5 winner")
    if (p8["phase7_summary_sha256"]!=inp["p7_hash"] or p8["phase7_run_signature"]!=inp["p7"]["run_signature"]
        or p8["feature_files"]!=inp["files"] or p8["feature_artifact_hashes"]!=inp["feature_hashes"]
        or p8["representation"]!=inp["selected"]["representation"] or p8["phase6_initial_parameter_sha256"]!=inp["parameter_hash"]):
        raise ValueError("Phase 8 provenance mismatch")
    regular=p8["regularization_experiments"]
    if len(regular)!=10 or any(r["status"]!="COMPLETE" for r in regular) or winner(regular)!=p8["best_dnn"]:
        raise ValueError("Phase 8 final model/regularization comparison incomplete")
    candidates,artifacts,primary_ml,primary_dnn,optimized,champion=candidate_manifest(root,inp,p4,p5,p8)
    # Check model predictions on validation features before opening test.
    y=inp["y"]["val"];texts=val.text;idx=np.linspace(0,len(y)-1,min(12,len(y)),dtype=int)
    matrices={};checked=set()
    for c in candidates:
        fp=c["pipeline_path"];vp=c["validation_matrix"]
        if (fp,vp) not in checked:
            pipeline=joblib.load(root/fp)
            x=as_csr32(sparse.load_npz(root/vp)) if vp.endswith(".npz") else np.load(root/vp,allow_pickle=False)
            if x.shape!=(len(y),c["feature_dimensions"]):raise ValueError("Validation matrix dimensions mismatch")
            expected=x[idx]
            actual=pipeline.transform(texts.iloc[idx])
            if sparse.issparse(x):
                delta=as_csr32(actual)-expected
                if delta.nnz and np.max(np.abs(delta.data))>1e-5:raise ValueError("Sparse feature pipeline mismatch")
                if not np.isfinite(x.data).all() or (x.data.size and x.data.min()<0):raise ValueError("Invalid sparse features")
            else:
                if not np.isfinite(x).all():raise ValueError("Nonfinite validation features")
                np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=3e-4)
            matrices[vp]=x;checked.add((fp,vp))
        x=matrices[vp]
        if c["family"]=="traditional_ml":
            pipe=joblib.load(root/c["model_path"]);model=pipe.named_steps["classifier"]
            if not np.array_equal(model.classes_,np.arange(len(labels))):raise ValueError("ML class-order mismatch")
            # Embedded feature steps and frozen shared pipeline must agree.
            actual=as_csr32(pipe[:-1].transform(texts.iloc[idx]));delta=actual-x[idx]
            if delta.nnz and np.max(np.abs(delta.data))>1e-5:raise ValueError("Embedded ML feature mismatch")
            pred=model.predict(x)
            del pipe,model
        else:
            model,meta=load_model(root/c["model_path"])
            if (meta["label_order"]!=labels or meta["representation"]!=c["feature_representation"]
                    or meta["run_signature"]!=c["source_run_signature"] or meta["epoch"]!=c["best_epoch"]
                    or model.layer_sizes[0]!=c["feature_dimensions"] or model.layer_sizes[-1]!=len(labels)
                    or model.parameter_count()!=c["parameter_count"]):
                raise ValueError("DNN architecture or checkpoint metadata mismatch")
            pred=model.predict(x);del model
        f=float(f1_score(y,pred,labels=np.arange(len(labels)),average="macro",zero_division=0))
        if abs(f-c["validation_macro_f1"])>1e-5:
            raise ValueError(f"Cannot reproduce prior validation score: {c['model_id']}")
        print(f"Verified {c['model_id']} — validation Macro F1 {f:.6f}",flush=True)
        gc.collect()
    summary_hashes={f"dataset/metadata/phase{i}_summary.json":file_hash(root/f"dataset/metadata/phase{i}_summary.json") for i in range(3,9)}
    plan={"format_version":1,"input_rows":inp["rows"],"input_sha256":inp["hashes"],"label_order":labels,
          "upstream_summary_sha256":summary_hashes,"source_artifact_hashes":artifacts,"candidates":candidates,
          "primary_ml_id":primary_ml,"primary_dnn_id":primary_dnn,"phase8_optimized_dnn_id":optimized,
          "validation_selected_deployment_id":champion,
          "selection_policy":"Primary ML is Phase 5 winner; primary DNN highest frozen validation Macro F1 (Phase 8 winner preferred in a tie); deployment winner between primary ML/DNN on validation Macro F1, stable ID tie.",
          "scope":"Six ML models, all Phase 6 feature DNNs, all six Phase 7 optimizers, all ten Phase 8 matched regularization/control models. Screening trials and alternative epochs remain validation-only.",
          "test_policy":"Freeze candidates and validation-selected deployment before parsing test. No fit, refit, calibration, architecture changes or test-driven selection.",
          "threads":threads,"bootstrap":{"repeats":1000,"seed":551,"method":"paired stratified percentile bootstrap of fixed predictions"},
          "runtime":{"python":platform.python_version(),"packages":{k:version(k) for k in ["numpy","pandas","scipy","scikit-learn","joblib","threadpoolctl"]}},
          "code_sha256":{p.name:file_hash(p) for p in [Path(__file__),Path(__file__).parent/"src/final_evaluation.py"]}}
    plan["run_signature"]=digest(plan)
    return inp,p3,train,val,plan


def freeze_plan(root,plan):
    path=root/"dataset/metadata/phase9_evaluation_plan.json"
    if path.exists():
        if read_json(path)!=plan:
            raise ValueError("Phase 9 plan is already frozen with different inputs/configuration. Do not alter it after test exposure.")
    else:json_save(path,plan)
    return path


def transformed_features(root,c,test,cache):
    path=c["pipeline_path"]
    if path in cache:return cache[path]
    pipe=joblib.load(root/path)
    start=time.perf_counter();x=pipe.transform(test.text);seconds=time.perf_counter()-start
    if sparse.issparse(x):
        x=as_csr32(x);finite=np.isfinite(x.data).all()
        if x.data.size and x.data.min()<0:raise ValueError("Nonnegative ML feature requirement failed")
    else:x=np.asarray(x,dtype=np.float32);finite=np.isfinite(x).all()
    if x.shape!=(len(test),c["feature_dimensions"]) or not finite:raise ValueError("Invalid test feature matrix")
    cache[path]=(x,seconds)
    return cache[path]


def prediction_checkpoint(path,c,plan,test,root,cache):
    sidecar=path.with_suffix(".json")
    if path.exists() and sidecar.exists():
        receipt=read_json(sidecar)
        if receipt!={"signature":plan["run_signature"],"model_id":c["model_id"],"sha256":file_hash(path)}:
            raise ValueError("Cached prediction fingerprint differs from frozen plan")
        with np.load(path,allow_pickle=False) as f:
            meta=json.loads(str(f["metadata"].item()))
            if meta["signature"]!=plan["run_signature"] or meta["model_id"]!=c["model_id"]:
                raise ValueError("Prediction checkpoint does not match frozen plan")
            pred=f["pred"];scores=f["scores"];zeros=f["zeros"]
        # Validate when calculating metrics below.
        if zeros.shape!=(len(test),):raise ValueError("Cached test rows mismatch")
        print("  Reusing frozen test predictions",flush=True)
        return pred,scores,zeros,meta
    x,seconds=transformed_features(root,c,test,cache)
    if c["family"]=="traditional_ml":
        pipe=joblib.load(root/c["model_path"]);model=pipe.named_steps["classifier"]
        pred,scores,kind,hard,score=infer_classifier(model,x);del model,pipe
    else:
        model,_=load_model(root/c["model_path"])
        pred,scores,kind,hard,score=infer_dnn(model,x);del model
    if kind!=c["score_kind"]:raise ValueError("Score type differs from frozen candidate")
    zeros=zero_rows(x)
    meta={"signature":plan["run_signature"],"model_id":c["model_id"],"kind":kind,
          "feature_transform_seconds":seconds,"classifier_predict_seconds":hard,"additional_score_seconds":score}
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(".tmp")
    def write():
        with tmp.open("wb") as f:np.savez_compressed(f,metadata=np.array(json.dumps(meta,allow_nan=False)),pred=pred,scores=scores,zeros=zeros)
        tmp.replace(path)
    retry_locked(write)
    json_save(sidecar,{"signature":plan["run_signature"],"model_id":c["model_id"],"sha256":file_hash(path)})
    return pred,scores,zeros,meta


def make_plots(root,plan,table,details,curves,plots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    plots.mkdir(parents=True,exist_ok=True)
    def finish(fig,name):
        fig.tight_layout();fig.savefig(plots/name,dpi=150,bbox_inches="tight");plt.close(fig)
    primary_ids=[r["model_id"] for r in plan["candidates"] if r["group"] in ("traditional_ml","optimizer")]
    primary_ids += ["dnn_reg_no_regularization",plan["phase8_optimized_dnn_id"]]
    primary_ids=list(dict.fromkeys(primary_ids))
    t=table[table.model_id.isin(primary_ids)].sort_values("test_macro_f1")
    fig,ax=plt.subplots(figsize=(11,8))
    yy=np.arange(len(t));ax.barh(yy-.18,t.validation_macro_f1,.35,label="Validation",color="#9ecae1")
    ax.barh(yy+.18,t.test_macro_f1,.35,label="Independent test",color="#2171b5")
    ax.set(yticks=yy,yticklabels=t.name,xlim=(0,1),xlabel="Macro F1",title="Frozen model comparison — main candidates");ax.legend()
    finish(fig,"01_ml_vs_dnn.png")
    fig,ax=plt.subplots(figsize=(10,8));t=table.sort_values("test_macro_f1")
    colors=["#2171b5" if x=="traditional_ml" else "#31a354" for x in t.family]
    ax.barh(t.name,t.test_macro_f1,color=colors);ax.set(xlim=(0,1),xlabel="Test Macro F1",title="All frozen candidate results (descriptive)")
    finish(fig,"02_all_models_test_f1.png")
    for group,name in [("representation","03_dnn_representations.png"),("optimizer","04_dnn_optimizers.png"),("regularization","05_regularization.png")]:
        t=table[table.group==group].sort_values("test_macro_f1")
        fig,ax=plt.subplots(figsize=(9,max(4,.42*len(t)+2)));y=np.arange(len(t))
        ax.barh(y-.18,t.validation_macro_f1,.34,label="Validation",color="#9ecae1")
        ax.barh(y+.18,t.test_macro_f1,.34,label="Test",color="#238b45")
        ax.set(yticks=y,yticklabels=t.name,xlim=(0,1),xlabel="Macro F1",title=f"Frozen {group} comparison");ax.legend()
        finish(fig,name)
    t=table[table.model_id.isin(primary_ids)].sort_values("training_model_seconds")
    fig,axes=plt.subplots(1,2,figsize=(15,7))
    axes[0].barh(t.name,t.training_model_seconds,color="#756bb1");axes[0].set_xscale("log")
    axes[0].set(xlabel="Seconds (log)",title="Prior model fitting / update loop")
    axes[1].barh(t.name,t.test_estimated_pipeline_predict_ms_per_article,color="#31a354");axes[1].set_xscale("log")
    axes[1].set(xlabel="ms per article (log)",title="Test feature transform + predict")
    finish(fig,"06_training_inference_time.png")
    labels=plan["label_order"];primary=[plan["primary_ml_id"],plan["primary_dnn_id"]]
    f1=pd.DataFrame({r:details[r].set_index("label").f1 for r in primary},index=labels)
    f1.columns=[table.set_index("model_id").loc[r,"name"] for r in primary]
    fig,ax=plt.subplots(figsize=(7,7));sns.heatmap(f1,annot=True,fmt=".3f",vmin=0,vmax=1,cmap="YlGnBu",ax=ax)
    ax.set(title="Per-class test F1 — validation-selected models",ylabel="Actual category");finish(fig,"07_primary_per_class_f1.png")
    for model_id in primary:
        d=table.set_index("model_id").loc[model_id]
        fig,ax=plt.subplots(figsize=(9,7))
        for label,(fpr,tpr) in curves[model_id].items():ax.plot(fpr,tpr,lw=1.2,label=label)
        ax.plot([0,1],[0,1],"--",color="gray");ax.set(xlabel="False positive rate",ylabel="True positive rate",
              title=f"{d['name']} — independent test ROC");ax.legend(fontsize=8,loc="lower right")
        finish(fig,f"roc_{model_id}.png")


def run_phase9(root=ROOT,threads=None):
    root=Path(root).resolve();started=time.perf_counter()
    if threads is None:threads=int(read_json(root/"dataset/metadata/phase8_summary.json")["training_config"]["threads"])
    if threads<1:raise ValueError("Positive thread count required")
    with threadpool_limits(limits=threads),config_context(working_memory=256):
        inp,p3,train,val,plan=preflight(root,threads)
        plan_path=freeze_plan(root,plan);signature=plan["run_signature"]
        metrics=root/"results/metrics/phase9"/signature;plots=root/"results/plots/phase9"/signature
        models=root/"models/phase9"/signature;checkpoints=root/"results/metrics/phase9_checkpoints"/signature
        for p in (metrics,plots,models):p.mkdir(parents=True,exist_ok=True)
        chosen={c["model_id"]:c for c in plan["candidates"]}
        deployment={"run_signature":signature,"selection":"validation Macro F1 only, frozen before test access",
                    "selected_model":chosen[plan["validation_selected_deployment_id"]],
                    "best_traditional":chosen[plan["primary_ml_id"]],"best_dnn":chosen[plan["primary_dnn_id"]],
                    "phase8_optimized_dnn":chosen[plan["phase8_optimized_dnn_id"]],
                    "label_order":plan["label_order"],"preprocessing":"src.preprocessing.clean_text",
                    "model_and_feature_hashes":{p:plan["source_artifact_hashes"][p] for c in (chosen[plan["validation_selected_deployment_id"]],chosen[plan["primary_dnn_id"]]) for p in (c["model_path"],c["pipeline_path"])},
                    "probability_policy":"Use predict_proba only if available; Linear SVM decision values are raw margins, not probabilities."}
        json_save(models/"deployment_manifest.json",deployment)
        summary=root/"dataset/metadata/phase9_summary.json"
        base={"run_signature":signature,"input_rows":plan["input_rows"],"input_sha256":plan["input_sha256"],
              "label_order":plan["label_order"],"evaluation_plan":plan_path.relative_to(root).as_posix(),
              "deployment_manifest":(models/"deployment_manifest.json").relative_to(root).as_posix(),
              "validation_selected_deployment_id":plan["validation_selected_deployment_id"],
              "primary_ml_id":plan["primary_ml_id"],"primary_dnn_id":plan["primary_dnn_id"],
              "phase8_optimized_dnn_id":plan["phase8_optimized_dnn_id"],"test_policy":plan["test_policy"],
              "upstream_summary_sha256":plan["upstream_summary_sha256"]}
        json_save(summary,{"status":"RUNNING",**base})
        print("Frozen evaluation manifest saved. Opening independent test CSV now ...",flush=True)
        _,paths=verify_frozen(root)
        test=load_training_part(paths["test"],p3["output_files"]["test"])
        if set(test.article_id)&(set(train.article_id)|set(val.article_id)):
            raise ValueError("Test article IDs overlap with training/validation")
        if test.text.duplicated().any() or set(test.text)&(set(train.text)|set(val.text)):
            raise ValueError("Unexpected exact text overlap in frozen test")
        labels=plan["label_order"];ymap={s:i for i,s in enumerate(labels)};y=test.labels.map(ymap).to_numpy(dtype=np.int64)
        csv_save(metrics/"test_row_mapping.csv",pd.DataFrame({"test_row_index":np.arange(len(test)),
                               "article_id":test.article_id,"actual_label":test.labels}))
        cache={};records=[];details={};curves={};primary_predictions={};primary_tables={};all_per_class=[]
        for j,c in enumerate(plan["candidates"],1):
            mid=c["model_id"];print(f"Evaluating {j}/{len(plan['candidates'])}: {mid}",flush=True)
            pred,scores,zeros,ct=prediction_checkpoint(checkpoints/f"{mid}.npz",c,plan,test,root,cache)
            if ct["kind"]!=c["score_kind"]:raise ValueError("Cached score semantics differ")
            measures,cm,per,roc=evaluate_scores(y,pred,scores,ct["kind"],labels)
            details[mid]=per;curves[mid]=roc
            row={**c,**{f"test_{k}":v for k,v in measures.items()},
                 "test_feature_transform_seconds":ct["feature_transform_seconds"],
                 "test_classifier_predict_seconds":ct["classifier_predict_seconds"],
                 "test_additional_score_seconds":ct["additional_score_seconds"],
                 "test_estimated_pipeline_predict_seconds":ct["feature_transform_seconds"]+ct["classifier_predict_seconds"],
                 "test_estimated_pipeline_predict_ms_per_article":1000*(ct["feature_transform_seconds"]+ct["classifier_predict_seconds"])/len(y),
                 "test_zero_feature_rows":int(zeros.sum()),"validation_minus_test_macro_f1":c["validation_macro_f1"]-measures["macro_f1"],
                 "test_rows":len(y),"test_misclassified":int((pred!=y).sum())}
            folder=metrics/mid;folder.mkdir(parents=True,exist_ok=True)
            tab=prediction_table(test,y,pred,scores,ct["kind"],labels,zeros)
            csv_save(folder/"test_predictions.csv",tab)
            df=pd.DataFrame(cm,columns=labels);df.insert(0,"actual_label",labels)
            csv_save(folder/"confusion_matrix.csv",df);csv_save(folder/"per_class_metrics.csv",per)
            roc_table=pd.concat([pd.DataFrame({"label":label,"fpr":xy[0],"tpr":xy[1]}) for label,xy in roc.items()],ignore_index=True)
            csv_save(folder/"roc_curves.csv",roc_table)
            json_save(folder/"test_metrics.json",row)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import seaborn as sns
            cm_dir=plots/"confusion_matrices";cm_dir.mkdir(parents=True,exist_ok=True)
            fig,ax=plt.subplots(figsize=(9,7))
            sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=labels,yticklabels=labels,ax=ax)
            ax.set(xlabel="Predicted category",ylabel="True category",title=f"{c['name']} — test confusion matrix")
            fig.tight_layout();fig.savefig(cm_dir/f"{mid}.png",dpi=135);plt.close(fig)
            if mid in (plan["primary_ml_id"],plan["primary_dnn_id"]):
                primary_predictions[mid]=pred.copy();primary_tables[mid]=tab
            all_per_class.append(per.assign(model_id=mid));records.append(row)
            csv_save(metrics/"model_comparison.csv",pd.DataFrame([{**r,"parameters":json.dumps(r["parameters"],sort_keys=True)} for r in records]))
            json_save(summary,{"status":"RUNNING",**base,"completed_models":len(records),"planned_models":len(plan["candidates"])})
            print(f"  test Macro F1={measures['macro_f1']:.6f}, accuracy={measures['accuracy']:.6f}",flush=True)
        table=pd.DataFrame(records)
        csv_save(metrics/"all_per_class_metrics.csv",pd.concat(all_per_class,ignore_index=True))
        # Compare the preselected pair only, not a test-chosen winner.
        a=plan["primary_ml_id"];b=plan["primary_dnn_id"]
        intervals=paired_stratified_bootstrap(y,primary_predictions[a],primary_predictions[b],len(labels),
                                              repeats=plan["bootstrap"]["repeats"],seed=plan["bootstrap"]["seed"])
        measures={"primary_ml_id":a,"primary_dnn_id":b,"intervals":intervals,**plan["bootstrap"]}
        json_save(metrics/"paired_bootstrap.json",measures)
        error_summary={}
        for mid,tab in primary_tables.items():
            errors,pairs,bins,flags,sample=error_tables(tab)
            md=metrics/"error_analysis"/mid;md.mkdir(parents=True,exist_ok=True)
            for name,frame in [("misclassified_articles",errors),("confusion_pairs",pairs),("error_by_length",bins),
                               ("error_by_text_flags",flags),("manual_review_sample",sample)]:
                csv_save(md/f"{name}.csv",frame)
            error_summary[mid]={"errors":len(errors),"sample_size":len(sample),
                                "top_confusion_pairs":json.loads(pairs.head(5).to_json(orient="records")),
                                "review_path":(md/"manual_review_sample.csv").relative_to(root).as_posix()}
        paired=pd.DataFrame({"article_id":test.article_id,"actual_label":test.labels,
                             "ml_correct":primary_predictions[a]==y,"dnn_correct":primary_predictions[b]==y})
        csv_save(metrics/"paired_predictions.csv",paired)
        both=int((paired.ml_correct&paired.dnn_correct).sum());ml_only=int((paired.ml_correct&~paired.dnn_correct).sum())
        dnn_only=int((~paired.ml_correct&paired.dnn_correct).sum());neither=int((~paired.ml_correct&~paired.dnn_correct).sum())
        make_plots(root,plan,table,details,curves,plots)
        # Separate descriptive test ranking from immutable deployment selection.
        descriptive=min(records,key=lambda r:(-r["test_macro_f1"],r["model_id"]))
        by_id={r["model_id"]:r for r in records}
        ordered=table.sort_values(["test_macro_f1","model_id"],ascending=[False,True])
        csv_save(metrics/"descriptive_test_ranking.csv",ordered.drop(columns=["parameters"]))
        manifest=file_manifest(root,[plan_path,*[p for folder in (metrics,plots,models,checkpoints) for p in folder.rglob("*") if p.is_file() and not p.name.endswith(".tmp")]])
        final={"status":"READY_FOR_STREAMLIT_APPLICATION",**base,"models_evaluated":len(records),
               "models":records,"validation_selected_deployment":by_id[plan["validation_selected_deployment_id"]],
               "best_traditional_validation_selected":by_id[a],"best_dnn_validation_selected":by_id[b],
               "phase8_optimized_dnn":by_id[plan["phase8_optimized_dnn_id"]],
               "descriptive_test_leader":descriptive,"paired_bootstrap":measures,
               "paired_correctness":{"both_correct":both,"ml_only_correct":ml_only,"dnn_only_correct":dnn_only,"both_wrong":neither},
               "error_analysis":error_summary,"comparison_csv":(metrics/"model_comparison.csv").relative_to(root).as_posix(),
               "artifact_hashes":manifest,"source_artifact_hashes":plan["source_artifact_hashes"],"warnings":[],
               "elapsed_seconds_this_run":time.perf_counter()-started,
               "limitations":["The test results are descriptive final evaluation; no model selection or refitting after test exposure.",
                   "Phase 8 screening and losing epoch checkpoints are intentionally not evaluated on test to prevent further search.",
                   "Training times are prior measured model-only fit/update times with different budgets; not search, feature fitting or wall time.",
                   "Inference timing excludes file load and Phase 3 normalization; shared transform time is included in each estimated pipeline latency.",
                   "SVM scores are uncalibrated decision margins; probability metrics are null for SVM. AUC uses class-wise scores.",
                   "Bootstrap intervals condition on one fixed data split and trained pair; they do not capture training-seed or data-source uncertainty.",
                   "Error patterns are descriptive, not automatically established causes. Original text is referenced by article ID and row index rather than redistributing the news corpus; manual review remains necessary.",
                   "Earlier source license and manual annotation review remain outstanding unless independently completed."]}
        json_save(summary,final)
        return final


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,help="Set BLAS threads before first evaluation; keep same value on resume")
    a=p.parse_args();r=run_phase9(threads=a.threads)
    def small(c):return {k:c[k] for k in ("model_id","validation_macro_f1","test_macro_f1","test_accuracy","test_roc_auc_ovr_macro")}
    print(json.dumps({"status":r["status"],"models_evaluated":r["models_evaluated"],
                      "validation_selected_deployment":small(r["validation_selected_deployment"]),
                      "best_dnn_validation_selected":small(r["best_dnn_validation_selected"]),
                      "descriptive_test_leader":small(r["descriptive_test_leader"])},indent=2))
    print("Full report: dataset/metadata/phase9_summary.json")
