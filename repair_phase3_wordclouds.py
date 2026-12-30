"""Complete only the missing Phase 3 Hindi word clouds; never change datasets."""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from datetime import datetime, timezone

import pandas as pd
from PIL import Image, features

from src.data_validation import file_hash, EXPECTED_LABELS, write_json
from src.eda import hindi_cloud

ROOT = Path(__file__).resolve().parent
FONT = ROOT / "assets" / "fonts" / "NotoSansDevanagari-Regular.ttf"
MISSING_CLOUD_WARNING = "Hindi word clouds unavailable: supply a Devanagari font via --font and a Pillow build with RAQM."
PARTITIONS = ("train", "val", "test")


def validate_frozen_outputs(root, report):
    if report["status"] not in {"REVIEW_REQUIRED", "READY_FOR_FEATURE_ENGINEERING"}:
        raise ValueError("Phase 3 did not finish; complete the original runner first.")
    if report["retained_exact_overlaps"] != 0 or report["retained_near_duplicate_pairs"] != 0:
        raise ValueError("Phase 3 leakage check did not pass.")
    if any(report["missing_classes"].values()):
        raise ValueError("Some categories are missing; resolve this before continuing.")
    paths = {}
    for p in PARTITIONS:
        entry = report["output_files"][p]
        path = root / "dataset" / "processed" / "phase3" / f"{p}.csv"
        if file_hash(path) != entry["sha256"]:
            raise ValueError(f"Frozen {p}.csv differs from Phase 3 fingerprint. No files changed.")
        if set(entry["class_distribution"]) != EXPECTED_LABELS:
            raise ValueError(f"{p} category set does not match Phase 2.")
        paths[p] = path
    if sum(report["output_files"][p]["rows"] for p in PARTITIONS) != report["retained_total"]:
        raise ValueError("Inconsistent retained row count.")
    return paths


def rebuild_frequencies(root, report, train_path):
    metrics = root / "results" / "metrics" / "phase3"
    stopwords = set((metrics / "effective_stopwords.txt").read_text(encoding="utf-8").splitlines())
    manifest = json.loads((metrics / "stopwords_manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256("\n".join(sorted(stopwords)).encode("utf-8")).hexdigest()
    if digest != manifest["sha256"] or len(stopwords) != manifest["effective_word_count"]:
        raise ValueError("Saved effective stopword list does not match its fingerprint.")
    by_label = defaultdict(Counter)
    counts = Counter()
    for chunk in pd.read_csv(train_path, usecols=["text", "labels"], chunksize=1000,
                             dtype=str, keep_default_na=False, encoding="utf-8-sig"):
        for text, label in zip(chunk.text, chunk.labels):
            counts[label] += 1
            by_label[label].update(w for w in text.split() if w not in stopwords and
                                   any("\u0900" <= ch <= "\u097f" and ch.isalpha() for ch in w))
    if dict(counts) != report["output_files"]["train"]["class_distribution"]:
        raise ValueError("Training class counts differ from the report.")
    overall = Counter()
    for freq in by_label.values():
        overall.update(freq)
    if len(overall) != report["eda"]["training_vocabulary_after_stopwords"]:
        raise ValueError("Recomputed training vocabulary differs from the report.")
    # Verify every existing recorded top term against the same frozen corpus.
    top = pd.read_csv(metrics / "frequent_words.csv", dtype={"word": str, "label": str},
                      keep_default_na=False, encoding="utf-8-sig")
    for label, word, count in top[["label", "word", "count"]].itertuples(index=False, name=None):
        source = overall if label == "ALL_TRAIN" else by_label[label]
        if source[word] != int(count):
            raise ValueError("Existing frequent-word counts differ from frozen corpus.")
    return {"all_train": overall, **dict(sorted(by_label.items()))}


def find_browser(explicit=None):
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"Browser not found: {path}")
        return path
    candidates = []
    for env in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        if os.environ.get(env):
            base = Path(os.environ[env])
            candidates.extend([base / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                               base / "Google" / "Chrome" / "Application" / "chrome.exe"])
    for command in ("chromium", "chromium-browser", "google-chrome", "microsoft-edge"):
        path = shutil.which(command)
        if path:
            candidates.append(Path(path))
    return next((p for p in candidates if p.is_file()), None)


BROWSER_RENDER = r"""async ({font, words}) => {
    const face = new FontFace('Phase3Hindi', 'url(data:font/ttf;base64,'+font+')');
    await face.load(); document.fonts.add(face);
    const canvas = document.createElement('canvas');
    canvas.width = 1400; canvas.height = 850;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#ffffff'; ctx.fillRect(0,0,1400,850);
    ctx.textBaseline = 'alphabetic'; ctx.direction = 'ltr';
    let state = 42;
    const rng = () => { state = (Math.imul(state,1664525)+1013904223)>>>0; return state/4294967296; };
    const rand = (a,b) => Math.floor(a+rng()*(b-a+1));
    const colors = ['#16566e','#245a90','#307f74','#8d5841','#3a446e'];
    const occupied = [];
    const max = words[0][1];
    for (const [word,count] of words) {
        const initial = Math.max(25,Math.floor(100*Math.pow(count/max,.55)));
        let done = false;
        for(let size=initial; size>=18 && !done; size-=5){
            ctx.font = size+'px Phase3Hindi';
            const m=ctx.measureText(word);
            const l = m.actualBoundingBoxLeft;
            const r = m.actualBoundingBoxRight;
            const a = m.actualBoundingBoxAscent;
            const d = m.actualBoundingBoxDescent;
            const w = Math.ceil(l+r), h = Math.ceil(a+d);
            if(w<=0 || h<=0 || w+16>=1400 || h+16>=850) continue;
            for(let attempt=0; attempt<180; attempt++){
                const x=rand(8,1400-w-8), y=rand(8,850-h-8);
                const q=[x-4,y-4,x+w+4,y+h+4];
                if(occupied.some(p=>q[0]<p[2] && q[2]>p[0] && q[1]<p[3] && q[3]>p[1])) continue;
                ctx.fillStyle = colors[occupied.length % colors.length];
                ctx.fillText(word,x+l,y+a); occupied.push(q); done=true; break;
            }
        }
    }
    if(!occupied.length) throw new Error('No words placed');
    return {png:canvas.toDataURL('image/png').split(',')[1], placed:occupied.length};
}"""


def render_clouds(freqs, directory, font, renderer="auto", browser_path=None):
    if not font.is_file():
        raise FileNotFoundError(f"Devanagari font not found: {font}")
    placed = {}
    if renderer in {"auto", "raqm"} and features.check_feature("raqm"):
        for name, freq in freqs.items():
            if not freq:
                raise ValueError(f"Empty frequency list: {name}")
            placed[name] = hindi_cloud(freq, directory / f"wordcloud_{name}.png", font)
        actual = "Pillow RAQM"
    elif renderer == "raqm":
        raise RuntimeError("Pillow RAQM is not available. Use --renderer browser instead.")
    else:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError("RAQM unavailable. Run: python -m pip install playwright ; then retry.") from exc
        exe = find_browser(browser_path)
        kwargs = {"headless": True}
        if exe:
            kwargs["executable_path"] = str(exe)
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(**kwargs)
            except Exception as exc:
                raise RuntimeError("Cannot launch Edge/Chrome/Chromium. Supply --browser path-to-exe or run python -m playwright install chromium.") from exc
            try:
                page = browser.new_page()
                page.set_content("<!doctype html><meta charset=utf-8><title>Local word cloud renderer</title>")
                encoded_font = base64.b64encode(font.read_bytes()).decode("ascii")
                for name, freq in freqs.items():
                    if not freq:
                        raise ValueError(f"Empty frequency list: {name}")
                    result = page.evaluate(BROWSER_RENDER, {"font": encoded_font, "words": freq.most_common(55)})
                    path = directory / f"wordcloud_{name}.png"
                    path.write_bytes(base64.b64decode(result["png"]))
                    placed[name] = int(result["placed"])
            finally:
                browser.close()
        actual = "Chromium Canvas (shaped Devanagari)"
    # Verify that the completed images are nonblank 1400 x 850 PNGs.
    for name, n in placed.items():
        with Image.open(directory / f"wordcloud_{name}.png") as im:
            if im.format != "PNG" or im.size != (1400, 850) or n <= 0:
                raise RuntimeError(f"Invalid cloud: {name}")
            rgb = im.convert("RGB")
            if all(lo == hi == 255 for lo, hi in rgb.getextrema()):
                raise RuntimeError(f"Blank cloud: {name}")
    return placed, actual


def repair(root=ROOT, font=FONT, renderer="auto", browser_path=None):
    root, font = Path(root).resolve(), Path(font).resolve()
    summary_path = root / "dataset" / "metadata" / "phase3_summary.json"
    metrics = root / "results" / "metrics" / "phase3"
    plots = root / "results" / "plots" / "phase3"
    report = json.loads(summary_path.read_text(encoding="utf-8"))
    paths = validate_frozen_outputs(root, report)
    print("Verified all three dataset fingerprints. Recomputing only training word frequencies ...", flush=True)
    freqs = rebuild_frequencies(root, report, paths["train"])
    expected = {"all_train", *EXPECTED_LABELS}
    if set(freqs) != expected:
        raise ValueError("Cannot generate all twelve expected clouds.")
    plots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="phase3-clouds-", dir=root) as stage_name:
        stage = Path(stage_name)
        placed, actual = render_clouds(freqs, stage, font, renderer, browser_path)
        if set(placed) != expected:
            raise RuntimeError("Cloud set incomplete; not updating status.")
        # Publish only after every cloud is verified.
        for name in sorted(expected):
            (stage / f"wordcloud_{name}.png").replace(plots / f"wordcloud_{name}.png")
    report["eda"]["wordcloud_generated_words"] = placed
    report["eda"]["hindi_font"] = str(font)
    report["eda"]["warnings"] = [w for w in report["eda"]["warnings"] if w != MISSING_CLOUD_WARNING]
    report["wordcloud_repair"] = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "renderer": actual,
        "font_sha256": file_hash(font),
        "dataset_fingerprints_verified": True,
        "wordclouds_generated": len(placed),
        "dataset_modified": False,
    }
    report["status"] = "REVIEW_REQUIRED" if report["eda"]["warnings"] else "READY_FOR_FEATURE_ENGINEERING"
    write_json(metrics / "eda_statistics.json", report["eda"])
    write_json(summary_path, report)
    return {"status": report["status"], "wordclouds_generated": len(placed),
            "renderer": actual, "retained_total": report["retained_total"], "warnings": report["eda"]["warnings"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, default=FONT)
    parser.add_argument("--renderer", choices=("auto", "raqm", "browser"), default="auto")
    parser.add_argument("--browser", type=Path, help="Optional Edge/Chrome/Chromium executable")
    args = parser.parse_args()
    print(json.dumps(repair(font=args.font, renderer=args.renderer, browser_path=args.browser), indent=2))
