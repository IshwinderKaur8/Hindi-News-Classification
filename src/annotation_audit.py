"""Conflict audit and blind training-only sample. Existing review files are immutable here."""
import pandas as pd
from pathlib import Path
from src.data_validation import DATA_DIR, EXPECTED_LABELS, load_dataset, text_hash, write_json

SEED = 42
SAMPLES_PER_CLASS = 30
FIELDS = ["annotator_1", "annotator_2", "adjudicated_label", "ambiguous", "notes"]

def read_review(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")

def save_new(df, path):
    # Exclusive creation prevents accidental overwrite, even on a repeated run.
    with open(path, "x", encoding="utf-8-sig", newline="") as f:
        df.to_csv(f, index=False)

def audit_conflicts(raw, metadata_dir):
    data = raw[["text", "labels"]].copy()
    data["article_id"] = data.text.map(text_hash)
    groups = data.groupby("article_id").labels.nunique()
    ids = groups[groups > 1].index
    conflicts = data[data.article_id.isin(ids)].sort_values(["article_id", "labels"])
    path = metadata_dir / "annotation_conflicts.csv"
    if not path.exists():
        save_new(conflicts[["article_id", "text", "labels"]], path)
    else:
        existing = read_review(path)
        if not {"article_id","text","labels"} <= set(existing):
            raise ValueError("Existing conflict CSV schema is invalid")
        if not existing.text.map(text_hash).eq(existing.article_id).all():
            raise ValueError("Existing conflict CSV contains invalid text IDs")
        if existing.groupby(["article_id","labels"]).size().to_dict() != conflicts.groupby(["article_id","labels"]).size().to_dict():
            raise ValueError("Existing conflict CSV differs from raw; preserve it and investigate")
    return {"conflicting_groups": len(ids), "conflicting_records": len(conflicts)}

def create_annotation_sample(train, metadata_dir, per_class=SAMPLES_PER_CLASS):
    sample_path = metadata_dir / "annotation_sample.csv"
    ref_path = metadata_dir / "annotation_reference.csv"
    if sample_path.exists() != ref_path.exists():
        raise ValueError("Only one review file exists. Restore its matching sample/reference from backup; neither will be overwritten.")
    train = train[["text","labels"]].copy()
    train["article_id"] = train.text.map(text_hash)
    if train.article_id.duplicated().any():
        raise ValueError("Training IDs are not unique")
    if not sample_path.exists():
        selected = pd.concat([g.sample(n=min(per_class,len(g)), random_state=SEED)
                              for _,g in train.groupby("labels")], ignore_index=True)
        selected = selected.sample(frac=1, random_state=SEED).reset_index(drop=True)
        reference = selected[["article_id","labels"]]
        sample = selected[["article_id","text"]].copy()
        for field in FIELDS:
            sample[field] = ""
        save_new(reference, ref_path)
        save_new(sample, sample_path)
        action = "CREATED"
    else:
        sample, reference = read_review(sample_path), read_review(ref_path)
        action = "PRESERVED"
    if not {"article_id","text",*FIELDS} <= set(sample) or not {"article_id","labels"} <= set(reference):
        raise ValueError("Annotation CSV schema is invalid")
    if sample.article_id.duplicated().any() or reference.article_id.duplicated().any():
        raise ValueError("Duplicate annotation IDs")
    if set(sample.article_id) != set(reference.article_id):
        raise ValueError("Annotation sample/reference IDs differ")
    if not sample.text.map(text_hash).eq(sample.article_id).all():
        raise ValueError("Annotation text has been changed")
    expected = train.set_index("article_id").labels
    if not reference.article_id.isin(expected.index).all() or not reference.article_id.map(expected).eq(reference.labels).all():
        raise ValueError("Review reference does not match training snapshot")
    return {"manual_sample_size":len(sample), "sample_class_distribution":{str(k):int(v) for k,v in reference.labels.value_counts().items()},
            "sample_action":action, "samples_per_class_target":per_class, "random_seed":SEED}

def run_annotation_audit(data_dir=DATA_DIR, metadata_dir=None):
    data_dir = Path(data_dir)
    metadata_dir = Path(metadata_dir or data_dir/"metadata")
    metadata_dir.mkdir(parents=True, exist_ok=True)
    raw = load_dataset("raw", data_dir)
    report = audit_conflicts(raw, metadata_dir)
    del raw
    report.update(create_annotation_sample(load_dataset("train",data_dir), metadata_dir))
    write_json(metadata_dir/"phase2_annotation_audit.json", report)
    return report

if __name__ == "__main__":
    print(run_annotation_audit())
