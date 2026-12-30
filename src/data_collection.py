"""Reuse the local corpus, or explicitly recover raw.csv from the upstream clone."""
import argparse
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from src.data_validation import ROOT, DATA_DIR, EXPECTED_ROWS, file_hash, load_dataset, write_json

SOURCE_URL = "https://github.com/l3cube-pune/indic-nlp"
PAPER_URL = "https://aclanthology.org/2023.icon-1.37/"
SUBSET = Path("L3Cube-IndicNews/Hindi/LDC")
SOURCE_NAMES = ("Train", "Valid", "Test")

def git_info(repo,*args):
    try:
        return subprocess.check_output(["git","-C",str(repo),*args],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        return None

def find_repo(repo=None):
    if repo:
        p=Path(repo).expanduser().resolve()
        if not (p/SUBSET).is_dir():
            raise FileNotFoundError(f"Missing Hindi LDC directory in {p}")
        return p
    return next((p for p in (ROOT/"indic-nlp",ROOT.parent/"indic-nlp") if (p/SUBSET).is_dir()),None)

def source_path(repo,split):
    path=repo/SUBSET/f"Hindi_LDC_{split}.csv"
    if path.is_file():
        return path
    zipped=path.with_suffix(".csv.zip")
    if zipped.is_file():
        return zipped
    raise FileNotFoundError(f"Missing {path} or {zipped}")

def read_source(path):
    if path.suffix==".zip":
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if n.lower().endswith(".csv") and "__MACOSX" not in n]
            if len(names)!=1:
                raise ValueError(f"{path}: expected exactly one CSV member")
            with z.open(names[0]) as f:
                df=pd.read_csv(f)
    else:
        df=pd.read_csv(path)
    if "labels" not in df:
        choices=[c for c in ("label","category") if c in df]
        if len(choices)!=1:
            raise ValueError(f"{path}: ambiguous label schema")
        df=df.rename(columns={choices[0]:"labels"})
    if not {"text","labels"} <= set(df):
        raise ValueError(f"{path}: missing columns")
    return df[["text","labels"]]

def recover_raw(repo,data_dir=DATA_DIR):
    """Explicit recovery only. Never replace raw or regenerate existing splits."""
    data_dir=Path(data_dir)
    data_dir.mkdir(parents=True,exist_ok=True)
    output=data_dir/"raw.csv"
    if output.exists():
        raise FileExistsError(f"{output} already exists; no overwrite")
    parts=[read_source(source_path(repo,s)) for s in SOURCE_NAMES]
    df=pd.concat(parts,ignore_index=True)
    if len(df)!=EXPECTED_ROWS["raw"]:
        raise ValueError(f"Upstream row count changed: {len(df)}; inspect before adopting a new version")
    with output.open("x",encoding="utf-8",newline="") as f:
        df.to_csv(f,index=False)
    return output

def generate_source_manifest(repo=None,data_dir=DATA_DIR,metadata_dir=None):
    data_dir=Path(data_dir)
    metadata_dir=Path(metadata_dir or data_dir/"metadata")
    repo=find_repo(repo)
    manifest={
        "dataset_name":"L3Cube-IndicNews","subset":"Hindi LDC","language":"Hindi","script":"Devanagari",
        "source_repository":SOURCE_URL,"research_paper":PAPER_URL,
        "collection_method":"User acquired original upstream CSVs with prepare_data.py; existing local files reused",
        "created_at_utc":datetime.now(timezone.utc).isoformat(),
        "repository_commit":git_info(repo,"rev-parse","HEAD") if repo else None,
        "repository_remote":git_info(repo,"remote","get-url","origin") if repo else None,
        "repository_worktree_status":git_info(repo,"status","--porcelain") if repo else None,
        "upstream_partition_files":[],"license_candidates":[],
        "license_status":"UNVERIFIED","license_note":"A license candidate is not proof of dataset-specific rights. Verify scope and underlying publisher rights before distribution.",
        "article_level_urls_available":False,"publication_dates_available":False,
        "annotation_method":"Existing source categories; automated conflict audit and independent manual sample",
        "original_partitions_in_export":False,
        "source_content_match":"NOT_CHECKED",
        "files":{}
    }
    if repo:
        for split in SOURCE_NAMES:
            p=source_path(repo,split)
            manifest["upstream_partition_files"].append({"partition":split,"path":p.relative_to(repo).as_posix(),"sha256":file_hash(p),"size_bytes":p.stat().st_size})
        for p in repo.rglob("*"):
            if p.is_file() and ".git" not in p.relative_to(repo).parts and p.name.lower().startswith(("license","licence","copying")):
                manifest["license_candidates"].append({"path":p.relative_to(repo).as_posix(),"sha256":file_hash(p)})
        # Full corpus comparison is deliberately optional: source file hashes establish
        # the local clone version, not proof that raw.csv came from that exact version.
    for name in ("raw","train","val","test"):
        p=data_dir/f"{name}.csv"
        manifest["files"][name]={"path":f"dataset/{name}.csv","rows":len(load_dataset(name,data_dir)),"sha256":file_hash(p),"size_bytes":p.stat().st_size}
    write_json(metadata_dir/"phase2_source_manifest.json",manifest)
    return manifest

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,help="Path to existing indic-nlp clone")
    parser.add_argument("--recover-raw",action="store_true",help="Recreate missing raw.csv only, from an existing clone")
    args=parser.parse_args()
    if args.recover_raw:
        repo=find_repo(args.repo)
        if repo is None:
            parser.error("Local clone not found; supply --repo")
        print(recover_raw(repo))
    else:
        print(generate_source_manifest(args.repo))
