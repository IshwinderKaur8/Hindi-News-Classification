"""UCS551 Phase 5: fold-safe GridSearchCV and traditional ML validation."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import tempfile
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn import config_context
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, ParameterGrid, PredefinedSplit, StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.data_validation import EXPECTED_LABELS, file_hash, write_json
from src.feature_extraction import make_refit_pipeline, as_csr32
from src.feature_evaluation import matrix_stats
from src.ml_models import MODEL_IDS,MODEL_NAMES,make_estimator,search_grids,candidate_count
from src.ml_evaluation import SCORING,canonical_params,aggregate_candidates,evaluate_validation,generate_plots
from run_phase4 import verify_frozen,load_training_part,load_frozen_stopwords

ROOT=Path(__file__).resolve().parent
RUN_SCHEMA=1
DEFAULT={"seed":42,"folds":3,"profile":"standard","threads":4,"working_memory_mib":256,"max_iter":1500}
REQUIRED_ARTIFACTS=(
    "models/phase4/best_sparse_pipeline.joblib",
    "models/phase4/config.json",
    "models/phase4/feature_recipes.json",
    "models/phase4/label_mapping.json",
    "features/phase4/X_train_sparse.npz",
    "features/phase4/X_val_sparse.npz",
    "features/phase4/y_train.npy",
    "features/phase4/y_val.npy",
    "features/phase4/train_rows.csv",
    "features/phase4/val_rows.csv",
)


def validate_inputs(root):
    phase3,paths=verify_frozen(root)
    path=root/"dataset"/"metadata"/"phase4_summary.json"
    phase4=json.loads(path.read_text(encoding="utf-8"))
    if phase4["status"]!="READY_FOR_TRADITIONAL_ML" or phase4.get("warnings"):
        raise ValueError("Phase 4 is not marked ready without warnings.")
    for p in ("train","val","test"):
        if phase4["input_sha256"][p]!=phase3["output_files"][p]["sha256"] or phase4["input_rows"][p]!=phase3["output_files"][p]["rows"]:
            raise ValueError(f"Phase 4 {p} snapshot does not match frozen Phase 3.")
    for rel in REQUIRED_ARTIFACTS:
        if rel not in phase4["artifact_hashes"]:
            raise ValueError(f"Phase 4 artifact not listed: {rel}")
        artifact=root/rel
        if file_hash(artifact)!=phase4["artifact_hashes"][rel]["sha256"]:
            raise ValueError(f"Phase 4 artifact fingerprint differs: {rel}")
    cfg=json.loads((root/"models"/"phase4"/"config.json").read_text(encoding="utf-8"))
    recipe_data=json.loads((root/"models"/"phase4"/"feature_recipes.json").read_text(encoding="utf-8"))
    recipe=recipe_data["sparse"]
    if cfg!=phase4["config"]:
        raise ValueError("Phase 4 feature configuration differs from summary.")
    best=phase4["best_sparse"]
    if recipe["feature_id"]!=best["base_id"]:
        raise ValueError("Sparse feature recipe differs from Phase 4 selected base.")
    reduction=recipe["reduction"]
    if reduction is not None and (reduction.get("kind")!="chi2" or reduction["dimensions"]!=best["dimensions"]):
        raise ValueError("All six classifiers require the same nonnegative sparse recipe.")
    stopwords,stopwords_manifest=load_frozen_stopwords(root)
    if recipe_data["stopwords_manifest_sha256"]!=stopwords_manifest["sha256"]:
        raise ValueError("Frozen feature recipe uses a different stopword list.")
    label_map=json.loads((root/"models"/"phase4"/"label_mapping.json").read_text(encoding="utf-8"))
    labels=[label_map[str(i)] for i in range(len(label_map))]
    if labels!=phase4["label_order"] or set(labels)!=EXPECTED_LABELS:
        raise ValueError("Phase 4 label order mismatch.")
    train_df=load_training_part(paths["train"],phase3["output_files"]["train"])
    val_df=load_training_part(paths["val"],phase3["output_files"]["val"])
    if set(train_df.article_id)&set(val_df.article_id): raise ValueError("Training and validation IDs overlap")
    label_to_id={label:i for i,label in enumerate(labels)}
    for split,df in (("train",train_df),("val",val_df)):
        rows=pd.read_csv(root/"features"/"phase4"/f"{split}_rows.csv",dtype={"article_id":str,"label":str},keep_default_na=False)
        encoded=np.array([label_to_id[x] for x in df.labels],dtype=np.int64)
        stored=np.load(root/"features"/"phase4"/f"y_{split}.npy",allow_pickle=False)
        if (not np.array_equal(rows.row_index.to_numpy(),np.arange(len(df))) or
            rows.article_id.tolist()!=df.article_id.tolist() or rows.label.tolist()!=df.labels.tolist() or
            not np.array_equal(rows.label_id.to_numpy(),encoded) or not np.array_equal(stored,encoded)):
            raise ValueError(f"Phase 4 row/label alignment failure: {split}")
    return phase3,phase4,cfg,recipe,stopwords,labels,train_df,val_df


def load_final_features(root,phase4,y_train,y_val):
    train=as_csr32(sparse.load_npz(root/"features"/"phase4"/"X_train_sparse.npz"))
    val=as_csr32(sparse.load_npz(root/"features"/"phase4"/"X_val_sparse.npz"))
    expected=int(phase4["best_sparse"]["dimensions"])
    if train.shape!=(len(y_train),expected) or val.shape!=(len(y_val),expected):
        raise ValueError("Phase 4 sparse matrix shape mismatch")
    for x in (train,val):
        if not np.isfinite(x.data).all() or (len(x.data) and x.data.min()<0):
            raise ValueError("All six models must receive finite nonnegative sparse features")
    # Only artifacts created by the user's own Phase 4 run should ever be loaded.
    pipe=joblib.load(root/"models"/"phase4"/"best_sparse_pipeline.joblib")
    return train,val,pipe


def verify_matrix_reproduction(pipe,texts,expected):
    start=time.perf_counter()
    actual=as_csr32(pipe.transform(texts))
    elapsed=time.perf_counter()-start
    if actual.shape!=expected.shape:
        raise ValueError("Saved pipeline does not reproduce matrix dimensions")
    delta=actual-expected
    if delta.nnz and np.max(np.abs(delta.data))>1e-5:
        raise ValueError("Saved pipeline does not reproduce frozen matrix values")
    return elapsed


def fold_signature(ids,indices):
    h=hashlib.sha256()
    for i in indices:
        h.update(ids[int(i)].encode("utf-8")); h.update(b"\n")
    return h.hexdigest()


def fit_fold_features(cfg,recipe,stopwords,texts,y,fit_idx,hold_idx):
    """The hold-out fold is transformed only after training-fold fitting."""
    pipe=make_refit_pipeline(recipe["feature_id"],cfg,stopwords,reduction=recipe["reduction"])
    start=time.perf_counter()
    x_fit=as_csr32(pipe.fit_transform([texts[i] for i in fit_idx],y[fit_idx]))
    fit_seconds=time.perf_counter()-start
    start=time.perf_counter()
    x_hold=as_csr32(pipe.transform([texts[i] for i in hold_idx]))
    transform_seconds=time.perf_counter()-start
    if any(x.data.size and x.data.min()<0 for x in (x_fit,x_hold)):
        raise ValueError("Nonnegative sparse features are required for Multinomial NB")
    return x_fit,x_hold,{"feature_fit_seconds":fit_seconds,"holdout_transform_seconds":transform_seconds,
                         "fit_matrix":matrix_stats(x_fit),"holdout_matrix":matrix_stats(x_hold)}


def evaluate_grid_fold(name,grid,x,y,split,fold,cfg):
    """GridSearchCV on one fold's independently fitted matrix, no refit.

    Repeating over identical stratified folds and aggregating metrics yields the
    ordinary cross-validation means while avoiding repeated text transforms.
    """
    estimator=make_estimator(name,cfg["seed"],cfg["threads"],cfg["max_iter"])
    search=GridSearchCV(estimator,grid,scoring=SCORING,cv=split,n_jobs=1,
                        refit=False,error_score="raise",return_train_score=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",ConvergenceWarning)
        search.fit(x,y)
    convergence=[str(w.message) for w in caught if issubclass(w.category,ConvergenceWarning)]
    results=search.cv_results_
    rows=[]
    for i,params in enumerate(results["params"]):
        row={"model_id":name,"fold":fold,"params_json":canonical_params(params),"params":params}
        for key in ("macro_f1","accuracy","weighted_f1"):
            row[key]=float(results[f"split0_test_{key}"][i])
        row["fit_seconds"]=float(results["mean_fit_time"][i])
        row["score_seconds"]=float(results["mean_score_time"][i])
        rows.append(row)
    return rows,convergence


def load_checkpoint(path,signature,fold,fit_hash,hold_hash,model_id,grid):
    if not path.exists(): return None
    record=json.loads(path.read_text(encoding="utf-8"))
    if (record["signature"]!=signature or record["fold"]!=fold or record["model_id"]!=model_id
        or record["fit_ids_sha256"]!=fit_hash or record["holdout_ids_sha256"]!=hold_hash):
        raise ValueError(f"Invalid checkpoint identity: {path}")
    expected=sorted(canonical_params(p) for p in ParameterGrid(grid))
    actual=sorted(r["params_json"] for r in record["rows"])
    if actual!=expected or any(r["fold"]!=fold or r["model_id"]!=model_id for r in record["rows"]):
        raise ValueError(f"Incomplete/invalid checkpoint grid: {path}")
    return record


def publish(source,dest):
    for p in sorted(source.rglob("*")):
        if p.is_file():
            target=dest/p.relative_to(source)
            target.parent.mkdir(parents=True,exist_ok=True)
            p.replace(target)


def run_phase5(root=ROOT,config=None,fresh=False):
    root=Path(root).resolve()
    cfg={**DEFAULT,**(config or {})}
    if cfg["folds"]<2 or cfg["threads"]<1 or cfg["working_memory_mib"]<32 or cfg["max_iter"]<1:
        raise ValueError("Invalid CV folds, worker count, working memory or maximum iterations.")
    grids=search_grids(cfg["profile"])
    phase3,phase4,feature_cfg,recipe,stopwords,labels,train_df,val_df=validate_inputs(root)
    if min(train_df.labels.value_counts())<cfg["folds"]:
        raise ValueError("Too many CV folds for smallest class.")
    label_to_id={label:i for i,label in enumerate(labels)}
    y_train=np.array([label_to_id[x] for x in train_df.labels],dtype=np.int64)
    y_val=np.array([label_to_id[x] for x in val_df.labels],dtype=np.int64)
    texts=train_df.text.tolist(); val_texts=val_df.text.tolist(); ids=train_df.article_id.tolist()
    # Load and check exported train/validation matrices before committing to a long CV run.
    x_train,x_val,frozen_pipe=load_final_features(root,phase4,y_train,y_val)
    verify_matrix_reproduction(frozen_pipe,texts[:12],x_train[:12])
    shared_val_transform=verify_matrix_reproduction(frozen_pipe,val_texts,x_val)
    print(f"Verified Phase 3/4 fingerprints and saved sparse feature pipeline: {x_train.shape[0]:,} x {x_train.shape[1]:,}.",flush=True)

    versions={k:version(k) for k in ("numpy","pandas","scipy","scikit-learn","joblib","threadpoolctl","matplotlib")}
    signature_input={"schema":RUN_SCHEMA,"input_sha256":phase4["input_sha256"],
                     "phase4_artifacts":{k:phase4["artifact_hashes"][k]["sha256"] for k in REQUIRED_ARTIFACTS},
                     "feature_config":feature_cfg,"recipe":recipe,"config":cfg,
                     "grids":grids,"versions":versions,"python":platform.python_version(),
                     "code_sha256":{rel:file_hash(ROOT/rel) for rel in
                        ("run_phase5.py","src/ml_models.py","src/ml_evaluation.py","src/feature_extraction.py")}}
    signature=hashlib.sha256(canonical_params(signature_input).encode("utf-8")).hexdigest()
    checkpoint_dir=root/"results"/"metrics"/"phase5_checkpoints"/signature
    checkpoint_dir.mkdir(parents=True,exist_ok=True)
    if fresh:
        for p in checkpoint_dir.glob("fold_*__*.json"):p.unlink()
    write_json(checkpoint_dir/"run_manifest.json",signature_input)
    summary_path=root/"dataset"/"metadata"/"phase5_summary.json"
    write_json(summary_path,{"status":"RUNNING","run_signature":signature,"note":"Wait for completed Phase 5 artifacts."})
    start_total=time.perf_counter()
    splits=list(StratifiedKFold(cfg["folds"],shuffle=True,random_state=cfg["seed"]).split(np.zeros(len(y_train)),y_train))
    fold_assignment=np.zeros(len(y_train),dtype=np.int32)
    fold_details=[]; cv_rows=[]; warning_messages=[]; resumed_models=0; computed_models=0
    total_candidates=candidate_count(grids)
    print(f"CV: {cfg['folds']} folds × {total_candidates} candidates = {cfg['folds']*total_candidates} classifier fits; test set hash only.",flush=True)
    with threadpool_limits(limits=cfg["threads"]),config_context(working_memory=cfg["working_memory_mib"]):
        for fold,(fit_idx,hold_idx) in enumerate(splits,start=1):
            if np.any(fold_assignment[hold_idx]): raise ValueError("CV holdout overlap")
            fold_assignment[hold_idx]=fold
            fit_hash=fold_signature(ids,fit_idx); hold_hash=fold_signature(ids,hold_idx)
            records={}
            for name in MODEL_IDS:
                path=checkpoint_dir/f"fold_{fold:02d}__{name}.json"
                cached=load_checkpoint(path,signature,fold,fit_hash,hold_hash,name,grids[name])
                if cached: records[name]=cached
            missing=[m for m in MODEL_IDS if m not in records]
            print(f"Fold {fold}/{cfg['folds']}: {len(fit_idx):,} fit / {len(hold_idx):,} holdout; {len(records)} cached classifiers.",flush=True)
            if missing:
                print("  Fitting fresh vocabulary and IDF only on the fold's training documents ...",flush=True)
                x_fit,x_hold,feature_stats=fit_fold_features(feature_cfg,recipe,stopwords,texts,y_train,fit_idx,hold_idx)
                stacked=sparse.vstack((x_fit,x_hold),format="csr",dtype=np.float32)
                joined_y=np.concatenate((y_train[fit_idx],y_train[hold_idx]))
                predefined=PredefinedSplit(np.concatenate((np.full(len(fit_idx),-1,dtype=int),np.zeros(len(hold_idx),dtype=int))))
                del x_fit,x_hold
                for name in missing:
                    print(f"  GridSearchCV {MODEL_NAMES[name]}: {len(ParameterGrid(grids[name]))} candidates ...",flush=True)
                    rows,convergence=evaluate_grid_fold(name,grids[name],stacked,joined_y,predefined,fold,cfg)
                    record={"signature":signature,"fold":fold,"model_id":name,"fit_ids_sha256":fit_hash,
                            "holdout_ids_sha256":hold_hash,"feature_stats":feature_stats,
                            "rows":rows,"convergence_warnings":convergence,"completed_at_utc":datetime.now(timezone.utc).isoformat()}
                    write_json(checkpoint_dir/f"fold_{fold:02d}__{name}.json",record)
                    records[name]=record
                    computed_models+=1
                    print(f"    Best fold Macro F1: {max(r['macro_f1'] for r in rows):.5f}; checkpoint saved",flush=True)
                del stacked,joined_y,predefined
                gc.collect()
            else:
                feature_stats=records[MODEL_IDS[0]]["feature_stats"]
                print("  Reusing verified completed fold checkpoints.",flush=True)
            resumed_models+=len(MODEL_IDS)-len(missing)
            fold_details.append({"fold":fold,"fit_rows":len(fit_idx),"holdout_rows":len(hold_idx),
                "fit_ids_sha256":fit_hash,"holdout_ids_sha256":hold_hash,
                "fit_class_counts":{labels[int(k)]:int(v) for k,v in Counter(y_train[fit_idx]).items()},
                "holdout_class_counts":{labels[int(k)]:int(v) for k,v in Counter(y_train[hold_idx]).items()},
                **feature_stats,"feature_refit_this_run":bool(missing)})
            for name in MODEL_IDS:
                cv_rows.extend(records[name]["rows"])
                if records[name]["convergence_warnings"]:
                    warning_messages.append(f"CV fold {fold} {name}: {len(records[name]['convergence_warnings'])} convergence warning(s)")
        if np.any(fold_assignment==0) or len(cv_rows)!=total_candidates*cfg["folds"]:
            raise ValueError("Incomplete cross-validation results.")
        aggregate=aggregate_candidates(cv_rows,cfg["folds"])
        best_cv=aggregate[aggregate.rank_macro_f1==1].copy()
        if set(best_cv.model_id)!=set(MODEL_IDS): raise ValueError("Missing classifier CV winner")
        print("Cross-validation complete. Fitting selected hyperparameters on all training data ...",flush=True)

        with tempfile.TemporaryDirectory(prefix="phase5-",dir=root) as tmp:
            stage=Path(tmp); models=stage/"models"; metrics_dir=stage/"metrics"; plots=stage/"plots"
            for p in (models,metrics_dir,plots):p.mkdir()
            (metrics_dir/"confusion_matrices").mkdir()
            (metrics_dir/"validation_predictions").mkdir()
            validation_rows=[]; matrices={}; reports={}; curves={}; all_class_rows=[]
            for name in MODEL_IDS:
                row=best_cv[best_cv.model_id==name].iloc[0]
                params=json.loads(row.params_json)
                print(f"  Final {MODEL_NAMES[name]}: {params}",flush=True)
                estimator=make_estimator(name,cfg["seed"],cfg["threads"],cfg["max_iter"]).set_params(**params)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always",ConvergenceWarning)
                    start=time.perf_counter(); estimator.fit(x_train,y_train); elapsed=time.perf_counter()-start
                converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
                if not converged:warning_messages.append(f"Final {name}: convergence warning")
                detail,report,matrix,pred,score_values,roc=evaluate_validation(estimator,x_val,y_val,labels)
                scalar={k:v for k,v in detail.items() if k!="validation_class_ovr_auc"}
                entry={"model_id":name,"model_name":MODEL_NAMES[name],"selected_params":params,
                       "cv_macro_f1_mean":float(row.mean_macro_f1),"cv_macro_f1_std":float(row.std_macro_f1),
                       "cv_accuracy_mean":float(row.mean_accuracy),"cv_weighted_f1_mean":float(row.mean_weighted_f1),
                       "cv_selected_candidate_fit_seconds":float(row.total_fit_seconds),
                       **scalar,"classifier_fit_seconds":float(elapsed),"classifier_converged":converged,
                       "phase4_shared_feature_fit_seconds":float(phase4["best_sparse"]["feature_fit_seconds"]),
                       "estimated_pipeline_fit_seconds":float(phase4["best_sparse"]["feature_fit_seconds"]+elapsed),
                       "shared_validation_feature_transform_seconds":float(shared_val_transform),
                       "validation_estimated_pipeline_predict_seconds":float(shared_val_transform+scalar["validation_classifier_predict_seconds"]),
                       "model_path":f"models/phase5/{name}.joblib"}
                # Preserve the exact train-only Phase 4 feature pipeline and append fitted classifier.
                pipeline=Pipeline([*frozen_pipe.steps,("classifier",estimator)])
                sample_pred=pipeline.predict(val_texts[:5])
                if not np.array_equal(sample_pred,pred[:5]): raise ValueError("Saved pipeline prediction alignment failure")
                joblib.dump(pipeline,models/f"{name}.joblib",compress=3)
                entry["model_size_mib"]=(models/f"{name}.joblib").stat().st_size/(1024*1024)
                validation_rows.append(entry)
                matrices[name]=matrix; reports[name]=report; curves[name]=roc
                pd.DataFrame(matrix,index=labels,columns=labels).to_csv(metrics_dir/"confusion_matrices"/f"{name}.csv",index_label="actual_label")
                predictions=pd.DataFrame({"article_id":val_df.article_id,"actual_label":[labels[i] for i in y_val],
                    "predicted_label":[labels[i] for i in pred],"correct":pred==y_val})
                if score_values is not None:
                    predictions["predicted_class_score"]=score_values[np.arange(len(pred)),pred]
                    predictions["score_kind"]=detail["score_kind"]
                predictions.to_csv(metrics_dir/"validation_predictions"/f"{name}.csv",index=False)
                for label in labels:
                    all_class_rows.append({"model_id":name,"label":label,**report[label],
                        "ovr_auc":detail["validation_class_ovr_auc"].get(label)})
                print(f"    External validation Macro F1={entry['validation_macro_f1']:.5f}",flush=True)
                del estimator,pipeline,pred,score_values
                gc.collect()
            table=pd.DataFrame(validation_rows)
            table_for_csv=table.copy()
            table_for_csv["selected_params"]=table_for_csv.selected_params.map(canonical_params)
            table_for_csv.to_csv(metrics_dir/"validation_comparison.csv",index=False)
            pd.DataFrame([{k:v for k,v in r.items() if k!="params"} for r in cv_rows]).to_csv(metrics_dir/"cv_fold_scores.csv",index=False)
            aggregate.to_csv(metrics_dir/"cv_search_results.csv",index=False)
            best_cv.to_csv(metrics_dir/"cv_best_candidates.csv",index=False)
            pd.DataFrame(all_class_rows).to_csv(metrics_dir/"validation_per_class_metrics.csv",index=False)
            pd.DataFrame({"row_index":np.arange(len(train_df)),"article_id":ids,"label":train_df.labels,"heldout_fold":fold_assignment}).to_csv(metrics_dir/"cv_fold_assignments.csv",index=False)
            write_json(metrics_dir/"cv_fold_feature_statistics.json",fold_details)
            write_json(metrics_dir/"validation_classification_reports.json",reports)
            write_json(models/"label_mapping.json",{str(i):label for i,label in enumerate(labels)})
            write_json(models/"training_config.json",signature_input)
            generate_plots(table,best_cv,matrices,reports,curves,labels,MODEL_NAMES,plots)
            winner=min(validation_rows,key=lambda r:(-r["validation_macro_f1"],-r["cv_macro_f1_mean"],r["model_id"]))
            write_json(models/"best_model.json",{"model_id":winner["model_id"],"pipeline_path":winner["model_path"],
                                                "selection_metric":"external validation Macro F1"})
            artifact_hashes={}
            for source,dest in ((models,root/"models"/"phase5"),(metrics_dir,root/"results"/"metrics"/"phase5"),(plots,root/"results"/"plots"/"phase5")):
                for p in sorted(source.rglob("*")):
                    if p.is_file():
                        target=dest/p.relative_to(source)
                        artifact_hashes[target.relative_to(root).as_posix()]={"sha256":file_hash(p),"bytes":p.stat().st_size}
                publish(source,dest)
            result={
                "status":"READY_FOR_SCRATCH_DNN" if not warning_messages else "REVIEW_REQUIRED",
                "run_signature":signature,"input_rows":phase4["input_rows"],"input_sha256":phase4["input_sha256"],
                "phase4_feature_recipe":recipe,"phase4_sparse_dimensions":int(x_train.shape[1]),
                "config":cfg,"grids":grids,"cv_folds":cfg["folds"],"unique_candidates":total_candidates,
                "cv_classifier_fits":len(cv_rows),"resumed_model_fold_checkpoints":resumed_models,
                "computed_model_fold_checkpoints":computed_models,"cv_fold_feature_statistics":fold_details,
                "cv_selection_metric":"mean training-fold Macro F1; ties: lower population std then canonical parameter JSON",
                "best_model_selection_metric":"external validation Macro F1; ties: CV mean Macro F1 then stable model ID",
                "test_policy":"Only verified SHA-256 bytes; test articles and labels not loaded, transformed, tuned on or scored.",
                "cross_validation_method":"StratifiedKFold; fresh feature pipeline fit per training fold; GridSearchCV with refit=False and designated PredefinedSplit inside each fold; aggregate mean/std across all folds.",
                "models":validation_rows,"best_model":winner,"label_order":labels,
                "warnings":warning_messages,"artifact_hashes":artifact_hashes,
                "elapsed_seconds_this_run":time.perf_counter()-start_total,
                "runtime":{"python":platform.python_version(),"packages":versions},
                "limitations":["CV estimates are conditional on Phase 4's external-validation-selected representation; they are not unbiased final test estimates.",
                    "Only the chosen nonnegative sparse feature representation is used across the six traditional classifiers. Phase 4 already compared alternative representations using a fixed linear probe.",
                    "Validation scores are used to compare selected pipelines; final generalization metrics must use the independent test set only after all modeling choices are frozen.",
                    "Training/inference timing excludes shared feature fitting unless explicitly labeled. Estimated end-to-end inference adds one measured shared validation transform to classifier prediction.",
                    "Multiclass one-vs-rest AUC uses per-class probabilities or SVM decision margins; scores are not asserted to be calibrated.",
                    "Dataset-specific license verification and manual annotation audit remain outstanding from prior phases."],
            }
            write_json(summary_path,result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=("standard","compact"),default=DEFAULT["profile"])
    parser.add_argument("--folds",type=int,default=DEFAULT["folds"])
    parser.add_argument("--threads",type=int,default=DEFAULT["threads"])
    parser.add_argument("--working-memory-mib",type=int,default=DEFAULT["working_memory_mib"])
    parser.add_argument("--max-iter",type=int,default=DEFAULT["max_iter"])
    parser.add_argument("--fresh",action="store_true",help="Ignore existing matching CV checkpoints")
    args=parser.parse_args()
    config={"profile":args.profile,"folds":args.folds,"threads":args.threads,
            "working_memory_mib":args.working_memory_mib,"max_iter":args.max_iter}
    try:
        result=run_phase5(config=config,fresh=args.fresh)
    except Exception as exc:
        path=ROOT/"dataset"/"metadata"/"phase5_summary.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("status")=="RUNNING":
            old=json.loads(path.read_text(encoding="utf-8"))
            write_json(path,{"status":"FAILED","run_signature":old.get("run_signature"),"error":str(exc),
                             "note":"Rerun same command to reuse completed matching CV checkpoints."})
        raise
    output={k:result[k] for k in ("status","cv_folds","unique_candidates","cv_classifier_fits","resumed_model_fold_checkpoints","warnings")}
    output["best_model"]={k:result["best_model"][k] for k in ("model_name","selected_params","cv_macro_f1_mean","validation_accuracy","validation_macro_f1")}
    print(json.dumps(output,indent=2,ensure_ascii=False))
    print("Full report: dataset/metadata/phase5_summary.json")
