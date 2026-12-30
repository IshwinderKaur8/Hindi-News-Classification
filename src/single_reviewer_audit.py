"""Evaluate actual single-reviewer decisions without changing the existing audit CSV."""
from pathlib import Path
import pandas as pd

def evaluate_single_reviewer(sample, reference, labels, *, blank_ambiguity_means_no=False):
    """Return summary and a derived audit CSV. Missing categories are never inferred."""
    labels=set(labels)
    required={"article_id","text","annotator_1","adjudicated_label","ambiguous"}
    if not required<=set(sample) or not {"article_id","labels"}<=set(reference):
        raise ValueError("Missing required annotation CSV columns")
    if "annotator_2" in sample and sample["annotator_2"].astype(str).str.strip().ne("").any():
        raise ValueError("annotator_2 contains entries, inconsistent with the single-reviewer protocol; inspect without deleting values")
    if sample.article_id.duplicated().any() or reference.article_id.duplicated().any():
        raise ValueError("Duplicate annotation IDs")
    df=sample.merge(reference,on="article_id",how="outer",indicator=True,validate="one_to_one")
    if not df["_merge"].eq("both").all():raise ValueError("Annotation/reference IDs differ")
    for col in ["annotator_1","adjudicated_label","labels","ambiguous"]:
        df[col]=df[col].fillna("").astype(str).str.strip().str.lower()
        allowed={"yes","no",""} if col=="ambiguous" else labels | ({""} if col!="labels" else set())
        invalid=set(df[col])-allowed
        if invalid:raise ValueError(f"Invalid values in {col}: {sorted(invalid)}")
    # Adjudicated labels take precedence only when the SAME reviewer explicitly entered them.
    df["reviewed_label"]=df.adjudicated_label.where(df.adjudicated_label.ne(""),df.annotator_1)
    df["decision_source"]="missing"
    df.loc[df.annotator_1.ne(""),"decision_source"]="annotator_1"
    df.loc[df.adjudicated_label.ne(""),"decision_source"]="adjudicated_label"
    df["ambiguity_explicit"]=df.ambiguous
    blanks=df.ambiguous.eq("")
    if blank_ambiguity_means_no:df.loc[blanks,"ambiguous"]="no"
    decided=df.reviewed_label.ne("");assessed=df.ambiguous.ne("")
    complete=decided & assessed
    matches=df.labels.eq(df.reviewed_label)
    n=int(decided.sum())
    def rates(group):
        valid=group.reviewed_label.ne("");k=int(valid.sum())
        return {"evaluated_samples":k,"agreement":float(group.loc[valid,"labels"].eq(group.loc[valid,"reviewed_label"]).mean()) if k else None}
    report={"status":"COMPLETE" if len(df)>0 and complete.all() else "PENDING",
      "review_protocol":"SINGLE_REVIEWER", "reviewer_count":1,
      "total_samples":len(df),"completed_annotations":n,"fully_reviewed_samples":int(complete.sum()),
      "completion_rate":float(complete.mean()) if len(df) else 0.0,
      "missing_category_decisions":int((~decided).sum()),
      "ambiguity_assessed_samples":int(assessed.sum()),
      "ambiguous_samples":int(df.ambiguous.eq("yes").sum()),
      "ambiguity_rate":float(df.loc[assessed,"ambiguous"].eq("yes").mean()) if assessed.any() else None,
      "blank_ambiguity_normalized_to_no":int(blanks.sum()) if blank_ambiguity_means_no else 0,
      "both_fields_different":int((df.annotator_1.ne("") & df.adjudicated_label.ne("") & df.annotator_1.ne(df.adjudicated_label)).sum()),
      "category_changes":int((decided & ~matches).sum()),
      "original_label_agreement":{"evaluated_samples":n,"agreement":float(matches[decided].mean()) if n else None},
      "inter_annotator_agreement":None,"inter_annotator_agreement_note":"Not applicable: only one human reviewer. No second annotation or inter-annotator kappa generated.",
      "category_wise_agreement":{str(k):rates(g) for k,g in df.groupby("labels")},
      "sampling_note":"Class-balanced frozen training audit; this is not a prevalence-weighted corpus accuracy estimate.",
      "normalization_note":"Blank ambiguity means no only under reviewer attestation. Final label is an entered adjudicated_label, otherwise entered annotator_1. No missing labels are filled from source."}
    df["source_label_matches_review"]=matches.where(decided)
    keep=["article_id","labels","annotator_1","adjudicated_label","reviewed_label","decision_source","ambiguity_explicit","ambiguous","source_label_matches_review"]
    if "notes" in df:keep.append("notes")
    return report,df[keep].copy()
