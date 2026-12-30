"""Agreement metrics from actual entered labels, never generated labels."""
from pathlib import Path
import math
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from src.annotation_audit import read_review
from src.data_validation import METADATA_DIR, EXPECTED_LABELS, write_json

def agreement(a,b):
    valid = a.ne("") & b.ne("")
    a,b = a[valid],b[valid]
    n = len(a)
    kappa = None
    if n and len(set(a)|set(b)) > 1:
        value = float(cohen_kappa_score(a,b))
        kappa = value if math.isfinite(value) else None
    return {"evaluated_samples":n, "agreement":float(a.eq(b).mean()) if n else None, "cohen_kappa":kappa}

def evaluate_annotations(metadata_dir=METADATA_DIR, labels=EXPECTED_LABELS):
    metadata_dir = Path(metadata_dir)
    sample = read_review(metadata_dir/"annotation_sample.csv")
    ref = read_review(metadata_dir/"annotation_reference.csv")
    df = sample.merge(ref,on="article_id",how="outer",validate="one_to_one",indicator=True)
    if not df._merge.eq("both").all():
        raise ValueError("Review IDs differ")
    fields = ["annotator_1","annotator_2","adjudicated_label"]
    for col in fields + ["labels","ambiguous"]:
        df[col] = df[col].str.strip().str.lower()
        allowed = {"yes","no",""} if col=="ambiguous" else labels | ({""} if col!="labels" else set())
        invalid = set(df[col])-allowed
        if invalid:
            raise ValueError(f"{col}: invalid values {sorted(invalid)}")
    reviewed = df.adjudicated_label.ne("")
    assessed = df.ambiguous.ne("")
    complete = df[fields+["ambiguous"]].ne("").all(axis=1)
    report = {
        "total_samples":len(df), "completed_annotations":int(reviewed.sum()),
        "fully_reviewed_samples":int(complete.sum()),
        "completion_rate":float(complete.mean()) if len(df) else 0.0,
        "inter_annotator_agreement":agreement(df.annotator_1,df.annotator_2),
        "original_label_agreement":agreement(df.labels,df.adjudicated_label),
        "ambiguity_assessed_samples":int(assessed.sum()),
        "ambiguity_rate":float(df.loc[assessed,"ambiguous"].eq("yes").mean()) if assessed.any() else None,
        "category_wise_agreement":{str(k):agreement(g.labels,g.adjudicated_label) for k,g in df[reviewed].groupby("labels")},
        "status":"COMPLETE" if len(df) and complete.all() else "PENDING",
        "sampling_note":"Class-balanced training sample; unweighted agreement is not a corpus-wide estimate."
    }
    write_json(metadata_dir/"phase2_annotation_evaluation.json",report)
    return report

if __name__=="__main__":
    print(evaluate_annotations())
