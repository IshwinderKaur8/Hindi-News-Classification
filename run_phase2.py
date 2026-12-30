"""Single entrypoint. Do not run multiple instances concurrently."""
import argparse
import json
from pathlib import Path
from src.data_validation import validate_all, METADATA_DIR, write_json
from src.data_collection import generate_source_manifest
from src.annotation_audit import run_annotation_audit
from src.annotation_evaluation import evaluate_annotations

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,help="Optional path to the downloaded indic-nlp repository")
    args=parser.parse_args()
    validation=validate_all()
    if validation["status"]!="PASS":
        raise SystemExit("Validation failed; see dataset/metadata/phase2_validation_report.json")
    manifest=generate_source_manifest(args.repo)
    audit=run_annotation_audit()
    review=evaluate_annotations()
    summary={
        "validation":validation["status"],
        "snapshot_warnings":validation["warnings"],
        "rows":{k:v["rows"] for k,v in validation["datasets"].items()},
        "exact_partition_overlap":validation["partition_overlap"],
        "conflicting_groups":audit["conflicting_groups"],"conflicting_records":audit["conflicting_records"],
        "manual_sample_size":audit["manual_sample_size"],"sample_action":audit["sample_action"],
        "manual_annotation_status":review["status"],"completed_annotations":review["completed_annotations"],
        "license_status":manifest["license_status"],"repository_commit":manifest["repository_commit"],
        "near_duplicate_audit":"DEFERRED_TO_PHASE_3",
        "status":"AUTOMATED_CHECKS_PASSED_REVIEW_PENDING" if review["status"]!="COMPLETE" or manifest["license_status"]!="VERIFIED" else "AUTOMATED_CHECKS_PASSED"
    }
    write_json(METADATA_DIR/"phase2_summary.json",summary)
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print("Phase 2 reports saved to dataset/metadata/. Existing review files and dataset CSVs were not replaced.")

if __name__=="__main__":
    main()
