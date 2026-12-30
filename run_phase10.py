"""Phase 10 preflight + local-only Streamlit launcher (no model training)."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import importlib.metadata as metadata
from src.data_validation import file_hash
from src.phase10_inference import (
    EXAMPLES, verify_deployment, load_predictor, predict_article, DeploymentError
)

ROOT=Path(__file__).resolve().parent
def write_receipt(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    name=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,
                                         prefix=".phase10-",suffix=".tmp",delete=False) as f:
            name=f.name
            json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.write("\n")
        # Handle short-lived Windows file locks without touching earlier artifacts.
        for attempt in range(6):
            try:
                os.replace(name,path)
                break
            except PermissionError:
                if attempt==5: raise
                time.sleep(.15*(attempt+1))
    finally:
        if name and Path(name).exists(): Path(name).unlink()

def run_phase10(root=ROOT):
    root=Path(root).resolve()
    context=verify_deployment(root)
    checks=[]
    for mid in context.model_ids:
        model=load_predictor(context,mid)
        samples=[]
        for label,text in EXAMPLES.items():
            if label not in context.labels: continue
            item=predict_article(model,text,with_explanation=True)
            if item["status"]!="PREDICTED":
                # OOV examples are handled correctly but not counted as successful inferences.
                samples.append({"example_category":label,"status":item["status"]})
                continue
            samples.append({"example_category":label,"status":"PREDICTED",
                            "predicted_label":item["predicted_label"],
                            "score_kind":item["score_kind"],
                            "all_categories_scored":len(item["scores"])==len(context.labels),
                            "explanation_terms":len(item["explanation"])})
        if not any(s["status"]=="PREDICTED" for s in samples):
            raise DeploymentError(f"No demonstration input produced usable features for {mid}.")
        checks.append({"model_id":mid,"status":"PASS","examples":samples})
        print(f"Verified {mid}: {sum(s['status']=='PREDICTED' for s in samples)}/{len(samples)} original demo texts scored.",flush=True)
    result={
        "status":"READY_FOR_LOCAL_APPLICATION",
        "phase9_run_signature":context.plan["run_signature"],
        "phase9_summary_sha256":context.summary_sha256,
        "validation_selected_deployment_id":context.default_id,
        "available_model_ids":list(context.model_ids),
        "label_order":list(context.labels),
        "input_rows":context.summary["input_rows"],
        "models_evaluated_in_phase9":context.summary["models_evaluated"],
        "smoke_tests":checks,
        "runtime_warnings":list(context.runtime_warnings),
        "streamlit_version":metadata.version("streamlit"),
        "deployment_code_sha256":{rel:file_hash(ROOT/rel) for rel in
            ("app_phase10.py","run_phase10.py","src/phase10_inference.py",
             "src/preprocessing.py","src/feature_extraction.py","src/dnn.py",
             "src/phase10_ui.py","src/phase10_ui_assets/design.css",
             "static/phase10/fonts/Inter-Regular.ttf","static/phase10/fonts/Inter-Bold.ttf")},
        "notes":[
            "Only frozen models are loaded; no fit or test-data parsing.",
            "Original invented examples are operational checks, not a new accuracy benchmark; expected categories do not determine pass/fail.",
            "Linear SVM margins are not probabilities; the scratch DNN exposes softmax probabilities.",
            "App UI starts separately; this receipt records backend verification, not browser or public deployment.",
            "Manual annotation, provenance/license and human error-review obligations remain unresolved unless independently completed.",
        ],
    }
    path=root/"dataset/metadata/phase10_summary.json"
    write_receipt(path,result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-only",action="store_true",help="Verify artifacts and run smoke tests without launching Streamlit.")
    p.add_argument("--port",type=int,default=8501,help="Local Streamlit port")
    args=p.parse_args()
    if not 1<=args.port<=65535:p.error("Port must be between 1 and 65535.")
    try:
        r=run_phase10()
    except Exception as exc:
        print(f"Phase 10 verification FAILED: {exc}",file=sys.stderr)
        return 1
    print(json.dumps({k:r[k] for k in ("status","validation_selected_deployment_id","available_model_ids","models_evaluated_in_phase9","runtime_warnings")},indent=2))
    print("Full report: dataset/metadata/phase10_summary.json",flush=True)
    if args.check_only:return 0
    print(f"Opening the local application at http://localhost:{args.port}",flush=True)
    try:
        return subprocess.call([sys.executable,"-m","streamlit","run",str(ROOT/"app_phase10.py"),
                                "--server.address=127.0.0.1",f"--server.port={args.port}",
                                "--browser.gatherUsageStats=false","--server.fileWatcherType=none",
                                "--server.enableStaticServing=true","--client.toolbarMode=minimal",
                                "--theme.base=light","--theme.primaryColor=#2868D7",
                                "--theme.backgroundColor=#FFFFFF","--theme.secondaryBackgroundColor=#F7F8FA",
                                "--theme.textColor=#17243A",
                                "--theme.borderColor=#E8EDF3","--theme.showWidgetBorder=true"],cwd=ROOT)
    except KeyboardInterrupt:
        return 130
if __name__=="__main__":
    raise SystemExit(main())
