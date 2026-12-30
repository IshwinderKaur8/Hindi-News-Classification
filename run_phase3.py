"""Phase 3: freeze a cleaned, audited dataset for later feature engineering."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform
from importlib.metadata import version
import shutil
import tempfile
import pandas as pd
from src.data_validation import file_hash, normalize_text, text_hash, EXPECTED_LABELS, write_json
from src.preprocessing import clean_text, visible_text, tokenize, sentence_lengths, script_statistics, load_stopwords
from src.near_duplicates import find_pairs, shingle_hashes, plan_retention
from src.eda import generate_eda

ROOT=Path(__file__).resolve().parent
PARTITIONS=("train","val","test")

def check_snapshot(root):
    meta=root/"dataset"/"metadata"
    path=meta/"phase2_validation_report.json"
    report=json.loads(path.read_text(encoding="utf-8"))
    if report["status"]!="PASS" or report.get("warnings"):
        raise ValueError("Phase 2 must pass without snapshot warnings. Investigate before proceeding.")
    for name in ("raw",*PARTITIONS):
        p=root/"dataset"/f"{name}.csv"
        if file_hash(p)!=report["datasets"][name]["sha256"]:
            raise ValueError(f"{name}.csv has changed since Phase 2; refusing to proceed")
    return report

def run_phase3(root=ROOT, threshold=.85, font=None, stopwords_bundle=None):
    root=Path(root).resolve()
    if not 0<threshold<=1: raise ValueError("threshold must be in (0,1]")
    validation=check_snapshot(root)
    stopwords, stopword_info=stopwords_bundle if stopwords_bundle is not None else load_stopwords()
    data=root/"dataset"
    meta=data/"metadata"
    summary_path=meta/"phase3_summary.json"
    write_json(summary_path,{"status":"RUNNING","note":"Do not use processed files until current run completes."})
    records=[]
    shingles=[]
    original_counts=Counter()
    changes=Counter()
    # Preserve original IDs for mapping to Phase 2 annotation reviews.
    for partition in PARTITIONS:
        source=pd.read_csv(data/f"{partition}.csv",dtype=str,keep_default_na=False,encoding="utf-8-sig")
        print(f"Normalizing {partition}: {len(source):,} articles",flush=True)
        for raw, label in zip(source.text,source.labels):
            cleaned=clean_text(raw)
            article_id=text_hash(raw)
            records.append({"article_id":article_id,"partition":partition,"labels":label,"text":cleaned})
            shingles.append(shingle_hashes(cleaned))
            original_counts[label]+=1
            changes["cleaned_empty"]+=not bool(cleaned)
            changes["changed_vs_nfc_whitespace"]+=cleaned!=normalize_text(raw)
        del source
    print("Searching all partitions for exact and near duplicates ...",flush=True)
    pairs,candidates=find_pairs(shingles,threshold,lambda i,n,v:print(f"  {i:,}/{n:,}; {v:,} candidate comparisons",flush=True))
    del shingles
    decisions,groups=plan_retention(records,pairs)
    keep={i for i,(action,_) in decisions.items() if action=="keep"}
    # A retained pair would violate the threshold; a retained exact group would too.
    assert not any(i in keep and j in keep for i,j,_ in pairs)
    assert len({records[i]["text"] for i in keep})==len(keep)
    assert len(decisions)==len(records)
    labels_by_partition={p:Counter(records[i]["labels"] for i in keep if records[i]["partition"]==p) for p in PARTITIONS}
    lost={p:sorted(EXPECTED_LABELS-set(c)) for p,c in labels_by_partition.items()}
    actions=Counter(action for action,_ in decisions.values())
    pair_cross=Counter()
    for i,j,_ in pairs:
        if records[i]["partition"]!=records[j]["partition"]:
            pair_cross["_".join(sorted([records[i]["partition"],records[j]["partition"]]))]+=1
    clean_exact_groups=defaultdict(list)
    for i,r in enumerate(records):
        if r["text"]: clean_exact_groups[r["text"]].append(i)
    exact_groups=[g for g in clean_exact_groups.values() if len(g)>1]
    exact_cross=sum(len({records[i]["partition"] for i in g})>1 for g in exact_groups)
    del clean_exact_groups
    # Linguistic inspection uses only retained training articles.
    kept_train={records[i]["article_id"]:records[i] for i in keep if records[i]["partition"]=="train"}
    training_stats=[]
    sentences=Counter()
    frequencies=defaultdict(Counter)
    print("Computing training-only language statistics ...",flush=True)
    df=pd.read_csv(data/"train.csv",dtype=str,keep_default_na=False,encoding="utf-8-sig")
    for raw,label in zip(df.text,df.labels):
        aid=text_hash(raw)
        if aid not in kept_train: continue
        clean=kept_train[aid]["text"]
        tokens=clean.split()
        lengths=sentence_lengths(raw)
        sentences.update(lengths)
        de,la,total=script_statistics(visible_text(raw))
        frequencies[label].update(w for w in tokens if w not in stopwords and any("\u0900"<=ch<="\u097f" and ch.isalpha() for ch in w))
        training_stats.append({"article_id":aid,"labels":label,"original_word_count":len(raw.split()),
            "word_count":len(tokens),"sentence_count":len(lengths),
            "mean_sentence_words":sum(lengths)/len(lengths) if lengths else 0,
            "devanagari_share":de/total if total else 0,"latin_share":la/total if total else 0,
            "stopword_count":sum(w in stopwords for w in tokens)})
    del df
    if not training_stats: raise ValueError("No training articles survived; inspect threshold/data")
    # Stage all output before publishing; Phase 1/2 files are never modified.
    with tempfile.TemporaryDirectory(prefix="phase3-",dir=root) as stage_name:
        stage=Path(stage_name)
        processed,plots,metrics=stage/"processed",stage/"plots",stage/"metrics"
        for p in (processed,plots,metrics): p.mkdir()
        pd.DataFrame([{"article_id":r["article_id"],"source_partition":r["partition"],"label":r["labels"],
            "decision":decisions[i][0],"retained_article_id":records[decisions[i][1]]["article_id"] if decisions[i][1] is not None else ""}
            for i,r in enumerate(records)]).to_csv(metrics/"row_decisions.csv",index=False)
        columns=["left_id","right_id","left_partition","right_partition","left_label","right_label","jaccard"]
        pd.DataFrame([(records[i]["article_id"],records[j]["article_id"],records[i]["partition"],records[j]["partition"],records[i]["labels"],records[j]["labels"],score)
                      for i,j,score in pairs],columns=columns).to_csv(metrics/"near_duplicate_pairs.csv",index=False)
        group_rows=[]
        for g in groups:
            if len(g)>1:
                gid=min(records[i]["article_id"] for i in g)
                for i in g: group_rows.append({"component_id":gid,"article_id":records[i]["article_id"],"partition":records[i]["partition"],"label":records[i]["labels"]})
        pd.DataFrame(group_rows,columns=["component_id","article_id","partition","label"]).to_csv(metrics/"duplicate_components.csv",index=False)
        file_info={}
        for p in PARTITIONS:
            # Preserve original input ordering; no mixing or resplitting.
            rows=[{"text":r["text"],"labels":r["labels"],"article_id":r["article_id"],"source":"L3Cube-IndicNews Hindi LDC"} for i,r in enumerate(records) if i in keep and r["partition"]==p]
            dest=processed/f"{p}.csv"
            pd.DataFrame(rows,columns=["text","labels","article_id","source"]).to_csv(dest,index=False,encoding="utf-8")
            file_info[p]={"rows":len(rows),"sha256":file_hash(dest),"class_distribution":dict(labels_by_partition[p]),"path":f"dataset/processed/phase3/{p}.csv"}
        eda=generate_eda(records,decisions,training_stats,sentences,frequencies,original_counts,
                         validation["datasets"]["raw"]["class_distribution"],plots,metrics,font)
        write_json(metrics/"eda_statistics.json",eda)
        write_json(metrics/"stopwords_manifest.json",stopword_info)
        # Freeze the exact effective list for consistent optional Phase 4 ablations.
        (metrics/"effective_stopwords.txt").write_text("\n".join(sorted(stopwords))+"\n",encoding="utf-8")
        report={
            "status":"READY_FOR_FEATURE_ENGINEERING" if not any(lost.values()) and not eda["warnings"] else "REVIEW_REQUIRED",
            "input_rows":{p:validation["datasets"][p]["rows"] for p in PARTITIONS},
            "input_quality":{p:{k:validation["datasets"][p].get(k) for k in ("rows","missing_text","missing_labels","duplicate_text","non_devanagari_text")} for p in ("raw",*PARTITIONS)},
            "input_sha256":{p:validation["datasets"][p]["sha256"] for p in ("raw",*PARTITIONS)},
            "output_files":file_info,"input_total":len(records),"retained_total":len(keep),
            "row_decisions":dict(actions),"preprocessing_changes":dict(changes),
            "near_duplicate_threshold":threshold,"shingle_size":3,"candidate_comparisons":candidates,
            "near_duplicate_pairs_including_exact":len(pairs),"cross_partition_pairs_before":dict(pair_cross),
            "clean_exact_duplicate_groups":len(exact_groups),"cross_partition_clean_exact_groups_before":exact_cross,
            "duplicate_connected_components":sum(len(g)>1 for g in groups),
            "retained_exact_overlaps":0,"retained_near_duplicate_pairs":0,
            "missing_classes":lost,"stopword_policy":"Keep all words in model-ready text; use verified list for EDA and optional later ablations; negations protected.",
            "eda":eda,"runtime":{"python":platform.python_version(),"packages":{p:version(p) for p in ("pandas","numpy","matplotlib","seaborn","Pillow")}},
            "limitations":["Exact threshold on hashed word trigrams; not semantic paraphrase detection. Very short articles below 3 tokens receive exact-cleaned matching only.",
                "Connected components may join articles transitively; conflicting-label components are quarantined, never relabeled.",
                "Evaluation partitions are cleaned before model development; resulting sizes may differ from Phase 2. No rebalancing or new split.",
                "Sentence boundaries use punctuation heuristics; abbreviations and decimal points can over-split.",
                "Manual annotation and source license remain as recorded in Phase 2; no new rights or annotation claims."],
        }
        assert len(records)==sum(actions.values()) and len(keep)==sum(f["rows"] for f in file_info.values())
        for source,dest in [(processed,data/"processed"/"phase3"),(plots,root/"results"/"plots"/"phase3"),(metrics,root/"results"/"metrics"/"phase3")]:
            dest.mkdir(parents=True,exist_ok=True)
            # Remove obsolete generated word clouds from prior runs, not unrelated files.
            if source==plots:
                for p in dest.glob("wordcloud_*.png"): p.unlink()
            for p in source.iterdir(): p.replace(dest/p.name)
        write_json(summary_path,report)
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold",type=float,default=.85)
    parser.add_argument("--font",type=Path,help="Path to a Devanagari TTF; Windows Nirmala UI/Mangal autodetection")
    args=parser.parse_args()
    try:
        result=run_phase3(threshold=args.threshold,font=args.font)
    except Exception as exc:
        # If a run started, keep the manifest clearly non-ready on failure.
        summary=ROOT/"dataset"/"metadata"/"phase3_summary.json"
        if summary.exists():
            state=json.loads(summary.read_text(encoding="utf-8"))
            if state.get("status")=="RUNNING": write_json(summary,{"status":"FAILED","error":str(exc)})
        raise
    print(json.dumps({k:result[k] for k in ("status","input_total","retained_total","row_decisions","near_duplicate_pairs_including_exact","cross_partition_pairs_before","missing_classes")},indent=2))
    print("Full report: dataset/metadata/phase3_summary.json")
