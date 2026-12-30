"""UCS551 Phase 4: validation-only feature comparison and frozen artifacts."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, Normalizer, normalize
from threadpoolctl import threadpool_limits

from src.data_validation import EXPECTED_LABELS, file_hash, write_json
from src.feature_extraction import (
    BASE_IDS, CHAR_COMPONENT, WORD_COMPONENT, DEFAULT_CONFIG, CombinedFeatures,
    SVDPrefix, as_csr32, combine_features, make_features, normalized_prefix,
)
from src.feature_evaluation import evaluate_probe, generate_plots, rank_key

ROOT=Path(__file__).resolve().parent
PARTITIONS=("train","val","test")
COMPONENTS={WORD_COMPONENT,CHAR_COMPONENT}


def verify_frozen(root):
    summary=json.loads((root/"dataset"/"metadata"/"phase3_summary.json").read_text(encoding="utf-8"))
    if summary["status"]!="READY_FOR_FEATURE_ENGINEERING":
        raise ValueError("Phase 3 is not marked READY_FOR_FEATURE_ENGINEERING; finish its checks.")
    if summary["retained_exact_overlaps"]!=0 or summary["retained_near_duplicate_pairs"]!=0 or any(summary["missing_classes"].values()):
        raise ValueError("Phase 3 overlap or class coverage check failed")
    if summary.get("eda",{}).get("warnings"):
        raise ValueError("Phase 3 visualization warnings remain.")
    paths={}
    for part in PARTITIONS:
        p=root/"dataset"/"processed"/"phase3"/f"{part}.csv"
        entry=summary["output_files"][part]
        if file_hash(p)!=entry["sha256"]:
            raise ValueError(f"Frozen {part}.csv hash differs from Phase 3. No features fitted.")
        if set(entry["class_distribution"])!=EXPECTED_LABELS:
            raise ValueError(f"Frozen {part} lacks category coverage")
        paths[part]=p
    if sum(summary["output_files"][p]["rows"] for p in PARTITIONS)!=summary["retained_total"]:
        raise ValueError("Inconsistent Phase 3 retained row count")
    return summary,paths


def load_training_part(path, expected):
    df=pd.read_csv(path,usecols=["text","labels","article_id"],dtype=str,keep_default_na=False,encoding="utf-8-sig")
    if len(df)!=expected["rows"] or dict(Counter(df.labels))!=expected["class_distribution"]:
        raise ValueError(f"Row count or label distribution mismatch: {path}")
    if df.article_id.duplicated().any() or df.article_id.eq("").any() or df.text.str.strip().eq("").any():
        raise ValueError(f"Empty or repeated identifiers/text: {path}")
    return df


def load_frozen_stopwords(root):
    metrics=root/"results"/"metrics"/"phase3"
    words=tuple(sorted(set((metrics/"effective_stopwords.txt").read_text(encoding="utf-8").splitlines())))
    manifest=json.loads((metrics/"stopwords_manifest.json").read_text(encoding="utf-8"))
    digest=hashlib.sha256("\n".join(words).encode("utf-8")).hexdigest()
    if digest!=manifest["sha256"] or len(words)!=manifest["effective_word_count"] or not words:
        raise ValueError("Frozen stopword list is missing or changed.")
    return words,manifest


def validate_config(config):
    for name in ("word_max_features","char_max_features","min_df","svd_n_iter","probe_max_iter","threads"):
        if config[name]<1: raise ValueError(f"{name} must be positive")
    if config["vocab_sample_size"]<0: raise ValueError("vocab_sample_size must be >= 0")
    if not 0<config["max_df"]<=1: raise ValueError("max_df must lie in (0,1]")
    if config["probe_c"]<=0: raise ValueError("probe_c must be positive")
    if any(not dims or any(int(x)<1 for x in dims) for dims in (config["chi2_dims"],config["svd_dims"])):
        raise ValueError("Require positive chi-square and SVD dimensions")


def cache_pair(cache,key,train,val):
    sparse.save_npz(cache/f"{key}_train.npz",train,compressed=False)
    sparse.save_npz(cache/f"{key}_val.npz",val,compressed=False)


def read_pair(cache,key):
    return tuple(as_csr32(sparse.load_npz(cache/f"{key}_{p}.npz")) for p in ("train","val"))


def cleanup_cache(cache,key):
    for part in ("train","val"):
        (cache/f"{key}_{part}.npz").unlink(missing_ok=True)


def publish(source,dest):
    for p in sorted(source.rglob("*")):
        if p.is_file():
            relative=p.relative_to(source)
            target=dest/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            p.replace(target)


def run_phase4(root=ROOT,config=None):
    root=Path(root).resolve()
    cfg={**DEFAULT_CONFIG,**(config or {})}
    validate_config(cfg)
    previous,paths=verify_frozen(root)
    stopwords,stopword_manifest=load_frozen_stopwords(root)
    train_df=load_training_part(paths["train"],previous["output_files"]["train"])
    val_df=load_training_part(paths["val"],previous["output_files"]["val"])
    if set(train_df.article_id)&set(val_df.article_id):
        raise ValueError("Train and validation ID overlap")
    texts=train_df.text.tolist()
    val_texts=val_df.text.tolist()
    encoder=LabelEncoder().fit(train_df.labels)
    y_train=encoder.transform(train_df.labels)
    y_val=encoder.transform(val_df.labels)
    summary_path=root/"dataset"/"metadata"/"phase4_summary.json"
    write_json(summary_path,{"status":"RUNNING","note":"Do not load old Phase 4 artifacts until status is READY."})
    start_total=time.perf_counter()
    print(f"Verified frozen snapshot: {len(texts):,} train, {len(val_texts):,} validation, {previous['output_files']['test']['rows']:,} sealed test (hash only).",flush=True)
    with tempfile.TemporaryDirectory(prefix="phase4-",dir=root) as stage_dir, threadpool_limits(limits=cfg["threads"]):
        stage=Path(stage_dir)
        cache=stage/"cache"; models=stage/"models"; matrices=stage/"features"; metrics=stage/"metrics"; plots=stage/"plots"
        for p in (cache,models,matrices,metrics,plots): p.mkdir()
        (models/"representations").mkdir()
        rows=[]
        best_base=None
        timings={}
        vocabulary_stats={}
        # Each base gets the same train/validation split and fixed probe settings.
        for feature_id in BASE_IDS:
            print(f"Fitting {feature_id} ...",flush=True)
            if feature_id=="combined_tfidf":
                a,b=read_pair(cache,WORD_COMPONENT),read_pair(cache,CHAR_COMPONENT)
                start=time.perf_counter(); tr=combine_features(a[0],b[0]); combine_train=time.perf_counter()-start
                start=time.perf_counter(); va=combine_features(a[1],b[1]); combine_val=time.perf_counter()-start
                del a,b
                est=make_features(feature_id,cfg,stopwords)
                est.word_=joblib.load(models/"representations"/f"{WORD_COMPONENT}.joblib")
                est.char_=joblib.load(models/"representations"/f"{CHAR_COMPONENT}.joblib")
                est.n_features_out_=tr.shape[1]
                fit_seconds=sum(timings[key][0] for key in COMPONENTS)+combine_train
                transform_seconds=sum(timings[key][1] for key in COMPONENTS)+combine_val
                basis="component fit/transform times plus combination wall time (shared cached components)"
                vocabulary_stats[feature_id]={"dimensions":int(tr.shape[1]),"word_dimensions":int(est.word_.n_features_out_),"char_dimensions":int(est.char_.n_features_out_),"discovery_rows_word":est.word_.discovery_rows_,"discovery_rows_character":est.char_.discovery_rows_}
            else:
                est=make_features(feature_id,cfg,stopwords)
                start=time.perf_counter(); tr=est.fit_transform(texts,y_train); fit_seconds=time.perf_counter()-start
                start=time.perf_counter(); va=est.transform(val_texts); transform_seconds=time.perf_counter()-start
                basis="measured fit_transform training and transform validation"
                vocabulary_stats[feature_id]={"dimensions":int(tr.shape[1]),"discovery_rows":int(est.discovery_rows_)}
            timings[feature_id]=(fit_seconds,transform_seconds)
            result=evaluate_probe(feature_id,"base",feature_id,tr,va,y_train,y_val,cfg,fit_seconds,transform_seconds)
            result["timing_basis"]=basis
            result["incremental_reducer_fit_seconds"]=0.0
            rows.append(result)
            joblib.dump(est,models/"representations"/f"{feature_id}.joblib",compress=3)
            better=best_base is None or rank_key(result)<rank_key(best_base)
            if better:
                old=best_base["representation"] if best_base else None
                best_base=result
                if old and old not in COMPONENTS: cleanup_cache(cache,old)
            if better or feature_id in COMPONENTS:
                cache_pair(cache,feature_id,tr,va)
            print(f"  {tr.shape[1]:,} features; validation Macro F1={result['validation_macro_f1']:.5f}",flush=True)
            del est,tr,va
            gc.collect()
        base_id=best_base["representation"]
        base_train,base_val=read_pair(cache,base_id)
        for key in COMPONENTS-{base_id}: cleanup_cache(cache,key)
        base_est=joblib.load(models/"representations"/f"{base_id}.joblib")
        print(f"Selected base: {base_id}. Comparing reductions on it ...",flush=True)

        # Chi-square is a nonnegative-feature ranking heuristic (not a p-value claim).
        if base_train.data.size and base_train.data.min()<0: raise ValueError("Chi-square requires nonnegative features")
        chi_dims=sorted({min(int(k),base_train.shape[1]-1) for k in cfg["chi2_dims"] if base_train.shape[1]>1})
        if not chi_dims: raise ValueError("Insufficient feature dimensions for reduction")
        best_sparse=best_base
        best_selector=None
        top_features_written=False
        (models/"chi2").mkdir()
        for k in chi_dims:
            selector=SelectKBest(chi2,k=k)
            start=time.perf_counter(); tr=as_csr32(normalize(selector.fit_transform(base_train,y_train),norm="l2",copy=False)); elapsed=time.perf_counter()-start
            start=time.perf_counter(); va=as_csr32(normalize(selector.transform(base_val),norm="l2",copy=False)); transform=time.perf_counter()-start
            name=f"{base_id}__chi2_{k}"
            result=evaluate_probe(name,"chi2",base_id,tr,va,y_train,y_val,cfg,
                                  timings[base_id][0]+elapsed,timings[base_id][1]+transform)
            result["timing_basis"]="base fit/transform plus measured selector and row renormalization"
            result["incremental_reducer_fit_seconds"]=elapsed
            rows.append(result)
            joblib.dump(selector,models/"chi2"/f"chi2_{k}.joblib",compress=3)
            if not top_features_written:
                scores=np.asarray(selector.scores_,dtype=float)
                names=base_est.get_feature_names_out()
                ranking=np.argsort(-np.nan_to_num(scores,nan=-np.inf),kind="stable")[:100]
                pd.DataFrame({"rank":np.arange(1,len(ranking)+1),"feature":names[ranking],
                              "chi2_score":scores[ranking]}).to_csv(metrics/"top_chi2_features.csv",index=False,encoding="utf-8-sig")
                top_features_written=True
            if rank_key(result)<rank_key(best_sparse):
                best_sparse=result
                best_selector=selector
            print(f"  chi2({k}): validation Macro F1={result['validation_macro_f1']:.5f}",flush=True)
            del tr,va
        # Export selected sparse features/pipeline; the base and all candidate transformers remain available.
        sparse_steps=[("features",base_est)]
        if best_selector is not None:
            sparse_steps.append(("reduce",best_selector))
            best_tr=as_csr32(best_selector.transform(base_train)); best_va=as_csr32(best_selector.transform(base_val))
            normalizer=Normalizer(norm="l2",copy=False).fit(best_tr)
            best_tr=as_csr32(normalizer.transform(best_tr)); best_va=as_csr32(normalizer.transform(best_va))
            sparse_steps.append(("renormalize",normalizer))
        else:
            best_tr,best_va=base_train,base_val
        sparse.save_npz(matrices/"X_train_sparse.npz",best_tr,compressed=True)
        sparse.save_npz(matrices/"X_val_sparse.npz",best_va,compressed=True)
        joblib.dump(Pipeline(sparse_steps),models/"best_sparse_pipeline.joblib",compress=3)
        del best_tr,best_va

        # One maximum-rank decomposition; compare independently L2-normalized prefixes.
        rank=min(max(cfg["svd_dims"]),base_train.shape[0]-1,base_train.shape[1]-1)
        if rank<1: raise ValueError("Insufficient matrix rank for SVD")
        print(f"Fitting randomized Truncated SVD to rank {rank} (may take several minutes) ...",flush=True)
        svd=TruncatedSVD(n_components=rank,n_iter=cfg["svd_n_iter"],random_state=cfg["seed"],algorithm="randomized")
        start=time.perf_counter(); svd.fit(base_train); full_tr=svd.transform(base_train); svd_fit=time.perf_counter()-start
        start=time.perf_counter(); full_va=svd.transform(base_val); svd_transform=time.perf_counter()-start
        variance=np.asarray(svd.explained_variance_ratio_,dtype=float)
        if not np.isfinite(variance).all(): raise ValueError("Nonfinite SVD explained variance")
        rank=int(full_tr.shape[1])
        dims=sorted({min(int(d),rank) for d in cfg["svd_dims"]})
        best_dense=None
        for d in dims:
            start=time.perf_counter(); tr=normalized_prefix(full_tr,d); norm_train=time.perf_counter()-start
            start=time.perf_counter(); va=normalized_prefix(full_va,d); norm_val=time.perf_counter()-start
            name=f"{base_id}__svd_{d}"
            result=evaluate_probe(name,"svd",base_id,tr,va,y_train,y_val,cfg,
                                  timings[base_id][0]+svd_fit+norm_train,
                                  timings[base_id][1]+svd_transform+norm_val)
            result["timing_basis"]="base fit/transform plus shared largest-rank SVD and per-prefix normalization"
            result["incremental_reducer_fit_seconds"]=svd_fit
            result["cumulative_explained_variance"]=float(variance[:d].sum())
            rows.append(result)
            if best_dense is None or rank_key(result)<rank_key(best_dense):
                best_dense=result
            print(f"  svd({d}): validation Macro F1={result['validation_macro_f1']:.5f}",flush=True)
            del tr,va
        chosen=best_dense["dimensions"]
        dense_est=SVDPrefix(n_components=chosen,max_rank=max(cfg["svd_dims"]),n_iter=cfg["svd_n_iter"],seed=cfg["seed"])
        dense_est.svd_=svd; dense_est.actual_components_=chosen
        np.save(matrices/"X_train_dense.npy",normalized_prefix(full_tr,chosen),allow_pickle=False)
        np.save(matrices/"X_val_dense.npy",normalized_prefix(full_va,chosen),allow_pickle=False)
        joblib.dump(Pipeline([("features",base_est),("reduce",dense_est)]),models/"best_dense_pipeline.joblib",compress=3)
        np.save(matrices/"y_train.npy",y_train,allow_pickle=False)
        np.save(matrices/"y_val.npy",y_val,allow_pickle=False)
        for split,df,y in [("train",train_df,y_train),("val",val_df,y_val)]:
            pd.DataFrame({"row_index":np.arange(len(df)),"article_id":df.article_id,
                          "label_id":y,"label":df.labels}).to_csv(matrices/f"{split}_rows.csv",index=False)
        write_json(models/"label_mapping.json",{str(i):str(label) for i,label in enumerate(encoder.classes_)})
        write_json(models/"config.json",cfg)
        write_json(models/"feature_recipes.json",{
            "base": {"feature_id":base_id,"reduction":None},
            "sparse":{"feature_id":base_id,"reduction":{"kind":"chi2","dimensions":best_sparse["dimensions"]} if best_selector is not None else None},
            "dense":{"feature_id":base_id,"reduction":{"kind":"svd","dimensions":chosen,"max_rank":max(cfg["svd_dims"])}},
            "stopwords_manifest_sha256":stopword_manifest["sha256"],
        })
        table=pd.DataFrame(rows)
        table.to_csv(metrics/"feature_comparison.csv",index=False)
        pd.DataFrame({"component":np.arange(1,len(variance)+1),"explained_variance_ratio":variance,
                      "cumulative_explained_variance":np.cumsum(variance)}).to_csv(metrics/"svd_explained_variance.csv",index=False)
        write_json(metrics/"vocabulary_statistics.json",vocabulary_stats)
        generate_plots(table,variance,plots)
        warnings_list=[]
        nonconverged=[r["representation"] for r in rows if not r["probe_converged"]]
        if nonconverged: warnings_list.append("LinearSVC convergence warning: "+", ".join(nonconverged))
        # Zero rows are recorded; a zero row is valid if the training vocabulary has no match.
        artifact_hashes={}
        destinations=[(models,root/"models"/"phase4"),(matrices,root/"features"/"phase4"),
                      (metrics,root/"results"/"metrics"/"phase4"),(plots,root/"results"/"plots"/"phase4")]
        for source,dest in destinations:
            for p in sorted(source.rglob("*")):
                if p.is_file():
                    target=dest/p.relative_to(source)
                    artifact_hashes[target.relative_to(root).as_posix()]={"sha256":file_hash(p),"bytes":p.stat().st_size}
            publish(source,dest)
        report={
            "status":"READY_FOR_TRADITIONAL_ML" if not warnings_list else "REVIEW_REQUIRED",
            "input_rows":{p:previous["output_files"][p]["rows"] for p in PARTITIONS},
            "input_sha256":{p:previous["output_files"][p]["sha256"] for p in PARTITIONS},
            "test_policy":"Only byte fingerprint checked; test articles and labels were not loaded or scored.",
            "selection_metric":"Validation Macro F1; ties favor fewer dimensions then stable ID",
            "probe":"LinearSVC fixed C, tolerance default, dual=auto; no hyperparameter tuning here",
            "config":cfg,"stopwords_manifest":stopword_manifest,
            "base_comparisons":len(BASE_IDS),"chi2_comparisons":len(chi_dims),"svd_comparisons":len(dims),
            "best_base":best_base,"best_sparse":best_sparse,"best_dense":best_dense,
            "all_experiments":rows,
            "svd_cumulative_explained_variance_selected":float(variance[:chosen].sum()),
            "label_order":list(map(str,encoder.classes_)),"vocabulary_statistics":vocabulary_stats,
            "artifact_hashes":artifact_hashes,"warnings":warnings_list,
            "elapsed_seconds":time.perf_counter()-start_total,
            "runtime":{"python":platform.python_version(),"packages":{k:version(k) for k in ["pandas","numpy","scipy","scikit-learn","joblib","matplotlib","threadpoolctl"]}},
            "limitations":["Vocabulary discovery uses a fixed stratified subset of training documents by default; IDF/chi-square/SVD/probe use full training data.",
                "BoW is L2-normalized count-based, TF-IDF uses smoothed IDF and log-scaled TF; character n-grams are within word boundaries and use Unicode codepoints.",
                "Chi-square scores on nonnegative weighted features are used only for feature ranking; no hypothesis-test interpretation. Selected rows are L2-renormalized for a fair scale.",
                "Reduced candidates are compared on the validation-selected base; not a full factorial feature/reduction search.",
                "SVD prefixes share one fit and use independently normalized rows; negative SVD components are not suitable for MultinomialNB.",
                "Use fresh text feature pipelines within CV; precomputed full-training features are appropriate only for training vs independent validation, not fold-level tuning.",
                "Final metrics require the untouched independent test set after all choices are frozen. No test claims in Phase 4."],
        }
        write_json(summary_path,report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vocab-sample",type=int,default=DEFAULT_CONFIG["vocab_sample_size"],help="Training vocabulary discovery cap; 0 uses all training articles")
    p.add_argument("--word-max-features",type=int,default=DEFAULT_CONFIG["word_max_features"])
    p.add_argument("--char-max-features",type=int,default=DEFAULT_CONFIG["char_max_features"])
    p.add_argument("--chi2-dims",nargs="+",type=int,default=DEFAULT_CONFIG["chi2_dims"])
    p.add_argument("--svd-dims",nargs="+",type=int,default=DEFAULT_CONFIG["svd_dims"])
    p.add_argument("--threads",type=int,default=DEFAULT_CONFIG["threads"])
    p.add_argument("--probe-max-iter",type=int,default=DEFAULT_CONFIG["probe_max_iter"])
    args=p.parse_args()
    config={"vocab_sample_size":args.vocab_sample,"word_max_features":args.word_max_features,
            "char_max_features":args.char_max_features,"chi2_dims":args.chi2_dims,
            "svd_dims":args.svd_dims,"threads":args.threads,"probe_max_iter":args.probe_max_iter}
    try:
        result=run_phase4(config=config)
    except Exception as exc:
        path=ROOT/"dataset"/"metadata"/"phase4_summary.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("status")=="RUNNING":
            write_json(path,{"status":"FAILED","error":str(exc)})
        raise
    output={k:result[k] for k in ("status","input_rows","base_comparisons","chi2_comparisons","svd_comparisons","warnings")}
    for name in ("best_base","best_sparse","best_dense"):
        output[name]={k:result[name][k] for k in ("representation","dimensions","validation_macro_f1")}
    print(json.dumps(output,indent=2))
    print("Full report: dataset/metadata/phase4_summary.json")
