"""Integrity checks for the Phase 1 snapshot; never edit input CSV files."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
METADATA_DIR = DATA_DIR / "metadata"
EXPECTED_LABELS = set("khel technology-news politics education national crime-news-hindi international business health-news-hindi entertainment automobile".split())
EXPECTED_ROWS = dict(raw=38522, train=23249, val=4982, test=4982)
EXPECTED_HASHES = dict(
    raw="6f3f5c219f08f5a5f4d2c4efae5aa0d5b5966ec4624938664258f89a76ff4d09",
    train="7bf64bc03f80e8071b61cf23759b6ac38563a18ad2f560fa0db8beb47b283069",
    val="515b29df12681f2932787cac2894cb54fc2ad9845ddce599d5924b11f9480a70",
    test="341ccc6b42de7daa3bd0f5a3afd97afaa69249b72c28447d525552f27effe907",
)
DEVANAGARI = re.compile(r"[\u0900-\u097f]")
SPACE = re.compile(r"\s+")

def normalize_text(text):
    return SPACE.sub(" ", unicodedata.normalize("NFC", str(text))).strip()

def text_hash(text):
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()

def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def write_json(path, data):
    """Atomic replacement for generated Phase 2 reports only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def load_dataset(name, data_dir=DATA_DIR):
    path = Path(data_dir) / f"{name}.csv"
    df = pd.read_csv(path, dtype="string", keep_default_na=False, encoding="utf-8-sig")
    if not {"text", "labels"} <= set(df):
        raise ValueError(f"{path}: expected text and labels columns")
    return df

def inspect_dataset(name, df, data_dir, expected_rows, labels):
    normalized = df.text.map(normalize_text)
    observed = set(df.labels) - {""}
    valid = normalized.ne("")
    stats = {
        "rows": len(df), "expected_rows": expected_rows.get(name), "columns": list(df),
        "missing_text": int(df.text.eq("").sum()), "missing_labels": int(df.labels.str.strip().eq("").sum()),
        "empty_text": int((~valid).sum()), "duplicate_text": int(normalized.duplicated().sum()),
        "non_devanagari_text": int((~normalized.str.contains(DEVANAGARI)).sum()),
        "unknown_labels": sorted(observed - labels), "missing_classes": sorted(labels - observed),
        "class_distribution": {str(k): int(v) for k,v in df.labels.value_counts().items()},
        "sha256": file_hash(Path(data_dir) / f"{name}.csv"),
    }
    stats["row_count_matches"] = expected_rows.get(name) in (None, len(df))
    return stats

def validate_all(data_dir=DATA_DIR, metadata_dir=None, expected_rows=EXPECTED_ROWS,
                 labels=EXPECTED_LABELS, expected_hashes=EXPECTED_HASHES):
    data_dir = Path(data_dir)
    metadata_dir = Path(metadata_dir or data_dir / "metadata")
    report = {"datasets": {}, "partition_overlap": {}, "errors": [], "warnings": []}
    raw_labels = defaultdict(set)
    split_ids = {}
    for name in ("raw", "train", "val", "test"):
        print(f"Validating {name}.csv ...")
        df = load_dataset(name, data_dir)
        stats = inspect_dataset(name, df, data_dir, expected_rows, labels)
        report["datasets"][name] = stats
        if not stats["row_count_matches"]:
            report["errors"].append(f"{name}: unexpected row count")
        if stats["unknown_labels"] or stats["missing_classes"]:
            report["errors"].append(f"{name}: category coverage mismatch")
        if name in expected_hashes and stats["sha256"] != expected_hashes[name]:
            report["warnings"].append(f"{name}: file bytes differ from Phase 1 snapshot; review before training")
        ids = df.text.map(text_hash)
        if name == "raw":
            for aid, label in zip(ids, df.labels):
                raw_labels[aid].add(label)
        else:
            for field in ("missing_text", "missing_labels", "empty_text", "duplicate_text", "non_devanagari_text"):
                if stats[field]:
                    report["errors"].append(f"{name}: {field}={stats[field]}")
            split_ids[name] = set(ids)
            mismatches = sum(raw_labels.get(aid) != {label} for aid, label in zip(ids, df.labels))
            stats["raw_membership_or_label_mismatches"] = mismatches
            if mismatches:
                report["errors"].append(f"{name}: {mismatches} rows absent from raw or have incompatible/conflicting labels")
        del df, ids
    for a,b in combinations(split_ids,2):
        count = len(split_ids[a] & split_ids[b])
        report["partition_overlap"][f"{a}_{b}"] = count
        if count:
            report["errors"].append(f"{a}/{b}: {count} exact overlaps")
    report["status"] = "FAIL" if report["errors"] else "PASS"
    report["scope"] = "Exact normalized matches only; near-duplicate audit is Phase 3."
    write_json(metadata_dir / "phase2_validation_report.json", report)
    return report

if __name__ == "__main__":
    result = validate_all()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    raise SystemExit(result["status"] != "PASS")
