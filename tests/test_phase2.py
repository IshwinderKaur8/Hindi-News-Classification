import hashlib
import json
import zipfile
from pathlib import Path
import pandas as pd
import unittest
import tempfile
from unittest.mock import patch
from src.data_validation import validate_all, normalize_text, text_hash, file_hash
from src.annotation_audit import run_annotation_audit, read_review
from src.annotation_evaluation import evaluate_annotations
from src.data_collection import read_source, generate_source_manifest

LABELS={"khel","education"}

def make_data(tmp_path):
    rows={
        "train":[("खेल पहला","khel"),("विद्यालय पहला","education")],
        "val":[("खेल दूसरा","khel"),("विद्यालय दूसरा","education")],
        "test":[("खेल तीसरा","khel"),("विद्यालय तीसरा","education")],
    }
    raw=sum(rows.values(),[])+[("खेल पहला","khel"),("नमूना विवाद","education"),("नमूना विवाद","khel")]
    for name, values in dict(raw=raw,**rows).items():
        pd.DataFrame(values,columns=["text","labels"]).to_csv(tmp_path/f"{name}.csv",index=False)
    return tmp_path

def validate(data):
    return validate_all(data,expected_rows={"raw":9,"train":2,"val":2,"test":2},labels=LABELS,expected_hashes={})

def check_test_normalization():
    assert normalize_text("भारत  समाचार\n")=="भारत समाचार"
    assert text_hash("भारत  समाचार")==text_hash("भारत समाचार")
    assert text_hash("भारत")!=text_hash("समाचार")

def check_test_validation_pass_and_originals_preserved(data):
    before={p.name:file_hash(p) for p in data.glob("*.csv")}
    result=validate(data)
    assert result["status"]=="PASS"
    assert result["partition_overlap"]=={"train_val":0,"train_test":0,"val_test":0}
    assert result["datasets"]["raw"]["duplicate_text"]==2
    assert before=={p.name:file_hash(p) for p in data.glob("*.csv")}

def check_test_cross_split_overlap(data):
    (data/"test.csv").write_bytes((data/"train.csv").read_bytes())
    result=validate(data)
    assert result["status"]=="FAIL"
    assert result["partition_overlap"]["train_test"]==2

def check_test_incorrect_label_not_in_raw(data):
    df=pd.read_csv(data/"train.csv")
    df.labels=df.labels.iloc[::-1].to_numpy()
    df.to_csv(data/"train.csv",index=False)
    assert validate(data)["datasets"]["train"]["raw_membership_or_label_mismatches"]==2

def check_test_conflicts_and_annotation_rerun(data):
    report=run_annotation_audit(data)
    assert report["conflicting_groups"]==1 and report["conflicting_records"]==2
    meta=data/"metadata"
    sample=meta/"annotation_sample.csv"
    ref=meta/"annotation_reference.csv"
    df=read_review(sample)
    df.loc[0,"annotator_1"]="khel"
    df.to_csv(sample,index=False,encoding="utf-8-sig")
    before=(file_hash(sample),file_hash(ref))
    assert run_annotation_audit(data)["sample_action"]=="PRESERVED"
    assert before==(file_hash(sample),file_hash(ref))

def check_test_missing_reference_does_not_overwrite(data):
    run_annotation_audit(data)
    meta=data/"metadata"
    p=meta/"annotation_sample.csv"
    old=p.read_bytes()
    (meta/"annotation_reference.csv").unlink()
    with unittest.TestCase().assertRaisesRegex(ValueError,"Only one"):
        run_annotation_audit(data)
    assert p.read_bytes()==old

def check_test_annotation_pending_then_completed(data):
    run_annotation_audit(data)
    meta=data/"metadata"
    result=evaluate_annotations(meta,labels=LABELS)
    assert result["status"]=="PENDING"
    assert result["inter_annotator_agreement"]["agreement"] is None
    path=meta/"annotation_sample.csv"
    sample=read_review(path)
    ref=read_review(meta/"annotation_reference.csv").set_index("article_id")
    for col in ("annotator_1","annotator_2","adjudicated_label"):
        sample[col]=sample.article_id.map(ref.labels)
    sample["ambiguous"]="no"
    sample.to_csv(path,index=False,encoding="utf-8-sig")
    result=evaluate_annotations(meta,labels=LABELS)
    assert result["status"]=="COMPLETE"
    assert result["original_label_agreement"]["agreement"]==1.0
    assert result["inter_annotator_agreement"]["cohen_kappa"]==1.0

def check_test_bad_annotation_rejected(data):
    run_annotation_audit(data)
    meta=data/"metadata"
    path=meta/"annotation_sample.csv"
    df=read_review(path)
    df.loc[0,"annotator_1"]="unknown"
    df.to_csv(path,index=False,encoding="utf-8-sig")
    with unittest.TestCase().assertRaisesRegex(ValueError,"invalid"):
        evaluate_annotations(meta,labels=LABELS)

def check_test_source_csv_and_zip(tmp_path):
    p=tmp_path/"source.csv"
    pd.DataFrame({"text":["भारत समाचार"],"category":["national"]}).to_csv(p,index=False)
    z=tmp_path/"source.csv.zip"
    with zipfile.ZipFile(z,"w") as f:
        f.write(p,arcname="nested/source.csv")
    assert read_source(p).equals(read_source(z))
    assert list(read_source(z))==["text","labels"]

def check_test_manifest_without_clone(data):
    with patch("src.data_collection.find_repo",return_value=None):
        report=generate_source_manifest(data_dir=data)
    assert report["license_status"]=="UNVERIFIED"
    assert report["repository_commit"] is None
    assert report["files"]["raw"]["rows"]==9
    assert report["files"]["raw"]["sha256"]==file_hash(data/"raw.csv")

class Phase2Tests(unittest.TestCase):
    def test_normalization(self):
        check_test_normalization()
    def test_validation_pass_and_originals_preserved(self):
        with tempfile.TemporaryDirectory() as root:
            check_test_validation_pass_and_originals_preserved(make_data(Path(root)))
    def test_cross_split_overlap(self):
        with tempfile.TemporaryDirectory() as root:
            check_test_cross_split_overlap(make_data(Path(root)))
    def test_incorrect_label_not_in_raw(self):
        with tempfile.TemporaryDirectory() as root:
            check_test_incorrect_label_not_in_raw(make_data(Path(root)))
    def test_conflicts_and_annotation_rerun(self):
        with tempfile.TemporaryDirectory() as root:
            check_test_conflicts_and_annotation_rerun(make_data(Path(root)))
    def test_missing_reference_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as root:
            check_test_missing_reference_does_not_overwrite(make_data(Path(root)))
    def test_annotation_pending_then_completed(self):
        with tempfile.TemporaryDirectory() as root:
            check_test_annotation_pending_then_completed(make_data(Path(root)))
    def test_bad_annotation_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            check_test_bad_annotation_rejected(make_data(Path(root)))
    def test_source_csv_and_zip(self):
        with tempfile.TemporaryDirectory() as root:
            check_test_source_csv_and_zip(Path(root))
    def test_manifest_without_clone(self):
        with tempfile.TemporaryDirectory() as root:
            check_test_manifest_without_clone(make_data(Path(root)))

if __name__=="__main__":
    unittest.main()
