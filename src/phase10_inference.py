"""Read-only deployment of the validation-frozen Phase 9 classifier(s)."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from src.data_validation import file_hash
from src.dnn import load_model
from src.preprocessing import clean_text, script_statistics

SUMMARY = "dataset/metadata/phase9_summary.json"
PLAN = "dataset/metadata/phase9_evaluation_plan.json"
MAX_CHARS = 25_000
MAX_EXPLANATION_TERMS = 12

DISPLAY = {
    "automobile": ("Automobile", "वाहन"),
    "business": ("Business", "व्यापार"),
    "crime-news-hindi": ("Crime news", "अपराध समाचार"),
    "education": ("Education", "शिक्षा"),
    "entertainment": ("Entertainment", "मनोरंजन"),
    "health-news-hindi": ("Health news", "स्वास्थ्य"),
    "international": ("International", "अंतरराष्ट्रीय"),
    "khel": ("Sports", "खेल"),
    "national": ("National", "राष्ट्रीय"),
    "politics": ("Politics", "राजनीति"),
    "technology-news": ("Technology", "प्रौद्योगिकी"),
}
# Original, invented demonstration headlines; not sourced from the dataset.
EXAMPLES = {
    "automobile": "कंपनी ने नई इलेक्ट्रिक कार पेश की, बैटरी की क्षमता और चार्जिंग तकनीक में सुधार",
    "business": "बाजार में तेजी के बीच कंपनी की तिमाही आय और मुनाफे में बढ़ोतरी",
    "crime-news-hindi": "पुलिस ने चोरी की शिकायत दर्ज की और जांच के लिए विशेष दल बनाया",
    "education": "विश्वविद्यालय ने प्रवेश परीक्षा की तारीख और आवेदन प्रक्रिया की घोषणा की",
    "entertainment": "नई हिंदी फिल्म का ट्रेलर जारी, निर्देशक और कलाकारों ने दी जानकारी",
    "health-news-hindi": "अस्पताल ने स्वास्थ्य जांच और बीमारी की रोकथाम पर जागरूकता अभियान चलाया",
    "international": "दो देशों के प्रतिनिधियों ने व्यापार और कूटनीतिक सहयोग पर वार्ता की",
    "khel": "क्रिकेट मैच में टीम ने शानदार बल्लेबाजी करते हुए फाइनल में जगह बनाई",
    "national": "देश के कई राज्यों में नई सार्वजनिक परिवहन सेवाओं की शुरुआत हुई",
    "politics": "संसद में विधेयक पर चर्चा, राजनीतिक दलों ने अपनी राय रखी",
    "technology-news": "नई मोबाइल तकनीक में तेज प्रोसेसर और बेहतर डेटा सुरक्षा की सुविधा",
}
def label_text(label):
    en, hi = DISPLAY.get(label, (label, label))
    return f"{hi} · {en}" if hi != en else label

class DeploymentError(ValueError):
    """Missing, incompatible or inconsistent local artifacts."""

class InputError(ValueError):
    """Input is invalid for this Hindi-news model."""

def read_json(path):
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as exc:
        raise DeploymentError(f"Cannot read {path.name}: {exc}") from exc

def local_path(root, relative):
    if not isinstance(relative, str) or "\\" in relative or ":" in relative:
        raise DeploymentError("Artifact must use a project-relative POSIX path.")
    p = Path(relative)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise DeploymentError(f"Invalid artifact path: {relative}")
    candidate = (root / p).resolve()
    if not candidate.is_relative_to(root):
        raise DeploymentError(f"Artifact escapes project directory: {relative}")
    return candidate

def verify_file(root, relative, entries):
    path = local_path(root, relative)
    entry = entries.get(relative)
    if (not isinstance(entry, dict) or not path.is_file() or
        path.stat().st_size != entry.get("bytes") or file_hash(path) != entry.get("sha256")):
        raise DeploymentError(f"Missing or modified frozen artifact: {relative}")
    return path

@dataclass
class VerifiedDeployment:
    root: Path
    summary: dict
    plan: dict
    manifest: dict
    labels: tuple
    candidates: dict
    model_ids: tuple
    runtime_warnings: tuple
    summary_sha256: str
    metrics_dir: str

    @property
    def default_id(self):
        return self.plan["validation_selected_deployment_id"]

    def metric_csv(self, model_id, filename):
        if model_id not in self.model_ids or filename not in {
            "per_class_metrics.csv", "confusion_matrix.csv", "roc_curves.csv"
        }:
            raise DeploymentError("Only the permitted aggregate model reports may be read.")
        rel = f"{self.metrics_dir}/{model_id}/{filename}"
        return pd.read_csv(verify_file(self.root, rel, self.summary["artifact_hashes"]))

def verify_deployment(root):
    """Validate frozen plan, role selections and files before any joblib load."""
    root = Path(root).resolve()
    summary_path = local_path(root, SUMMARY)
    summary = read_json(summary_path)
    if summary.get("status") != "READY_FOR_STREAMLIT_APPLICATION" or summary.get("warnings"):
        raise DeploymentError("Phase 9 must be completed without warnings.")
    try:
        artifacts = summary["artifact_hashes"]
        if summary["evaluation_plan"] != PLAN:
            raise DeploymentError("Unexpected frozen evaluation plan path.")
        plan = read_json(verify_file(root, PLAN, artifacts))
        signature = plan["run_signature"]
        canonical = {k: v for k, v in plan.items() if k != "run_signature"}
        if signature != hashlib.sha256(json.dumps(canonical, sort_keys=True, allow_nan=False).encode()).hexdigest():
            raise DeploymentError("Frozen evaluation plan signature mismatch.")
        if plan["format_version"] != 1:
            raise DeploymentError("Unsupported frozen plan version.")
        for key in ("run_signature", "input_rows", "input_sha256", "label_order",
                    "validation_selected_deployment_id", "primary_ml_id",
                    "primary_dnn_id", "phase8_optimized_dnn_id",
                    "source_artifact_hashes", "upstream_summary_sha256"):
            if summary[key] != plan[key]:
                raise DeploymentError(f"Phase 9 summary disagrees with plan: {key}")
        labels = tuple(plan["label_order"])
        if len(labels) < 2 or len(labels) != len(set(labels)) or any(not isinstance(l,str) or not l for l in labels):
            raise DeploymentError("Invalid frozen label order.")
        candidates = {r["model_id"]: r for r in plan["candidates"]}
        if len(candidates) != len(plan["candidates"]):
            raise DeploymentError("Duplicate frozen model IDs.")
        selected, ml, dnn, optimized = (plan[k] for k in
            ("validation_selected_deployment_id","primary_ml_id","primary_dnn_id","phase8_optimized_dnn_id"))
        if candidates[ml]["family"] != "traditional_ml" or any(candidates[i]["family"] != "scratch_dnn" for i in (dnn,optimized)):
            raise DeploymentError("Invalid model family for deployment role.")
        expected_dnn = min((r for r in candidates.values() if r["family"]=="scratch_dnn"),
                           key=lambda r:(-r["validation_macro_f1"],r["model_id"]!=optimized,r["model_id"]))["model_id"]
        if dnn != expected_dnn or selected != min((ml,dnn),key=lambda mid:(-candidates[mid]["validation_macro_f1"],mid)):
            raise DeploymentError("Validation-only selection does not reproduce.")
        manifest_path = f"models/phase9/{signature}/deployment_manifest.json"
        if summary["deployment_manifest"] != manifest_path:
            raise DeploymentError("Unexpected deployment manifest path.")
        manifest = read_json(verify_file(root, manifest_path, artifacts))
        if (manifest["run_signature"] != signature or manifest["label_order"] != list(labels)
            or manifest["preprocessing"] != "src.preprocessing.clean_text"):
            raise DeploymentError("Deployment manifest metadata mismatch.")
        roles = {"selected_model": selected, "best_traditional": ml, "best_dnn": dnn,
                 "phase8_optimized_dnn": optimized}
        for role, mid in roles.items():
            if manifest[role] != candidates[mid]:
                raise DeploymentError(f"Deployment role differs from frozen plan: {role}")
        expected_hashes = {candidates[mid][k]:plan["source_artifact_hashes"][candidates[mid][k]]
                           for mid in (selected,dnn) for k in ("model_path","pipeline_path")}
        if manifest["model_and_feature_hashes"] != expected_hashes:
            raise DeploymentError("Model/feature hashes disagree with frozen plan.")
        rows = summary["models"]
        row_by_id = {r["model_id"]:r for r in rows}
        if len(rows) != len(candidates) or len(rows)!=summary["models_evaluated"] or set(row_by_id)!=set(candidates):
            raise DeploymentError("Incomplete Phase 9 evaluation results.")
        metric_dir = f"results/metrics/phase9/{signature}"
        if summary["comparison_csv"] != f"{metric_dir}/model_comparison.csv":
            raise DeploymentError("Unexpected comparison table path.")
        verify_file(root, summary["comparison_csv"], artifacts)
        for mid,r in row_by_id.items():
            if any(r.get(k)!=v for k,v in candidates[mid].items()):
                raise DeploymentError(f"Evaluation row differs from frozen candidate: {mid}")
            saved = read_json(verify_file(root,f"{metric_dir}/{mid}/test_metrics.json",artifacts))
            if saved != r or r["test_rows"] != plan["input_rows"]["test"]:
                raise DeploymentError(f"Saved evaluation metrics disagree: {mid}")
        for key,mid in (("validation_selected_deployment",selected),
                        ("best_traditional_validation_selected",ml),("best_dnn_validation_selected",dnn),
                        ("phase8_optimized_dnn",optimized)):
            if summary[key] != row_by_id[mid]:
                raise DeploymentError(f"Inconsistent summary role: {key}")
        model_ids = tuple(dict.fromkeys((selected, ml, dnn)))
        for mid in model_ids:
            c = candidates[mid]
            for key in ("model_path","pipeline_path"):
                verify_file(root,c[key],plan["source_artifact_hashes"])
            for filename in ("per_class_metrics.csv","confusion_matrix.csv","roc_curves.csv"):
                verify_file(root,f"{metric_dir}/{mid}/{filename}",artifacts)
        # No corpus access. Check the originating summaries by byte hash only.
        for path, sha in plan["upstream_summary_sha256"].items():
            if file_hash(local_path(root,path)) != sha:
                raise DeploymentError(f"Upstream summary changed: {path}")
        # Pickled sklearn estimators are version-dependent. Refuse cross-version loading.
        runtime_warnings = []
        for package, recorded in plan["runtime"]["packages"].items():
            actual = version(package)
            if actual != recorded:
                if package == "scikit-learn":
                    raise DeploymentError(f"scikit-learn {actual} differs from saved {recorded}; restore the Phase 9 environment.")
                runtime_warnings.append(f"{package}: evaluated on {recorded}, now {actual}")
        return VerifiedDeployment(root,summary,plan,manifest,labels,candidates,model_ids,
                                  tuple(runtime_warnings),file_hash(summary_path),metric_dir)
    except DeploymentError:
        raise
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise DeploymentError(f"Invalid or incomplete deployment: {exc}") from exc

@dataclass
class Predictor:
    context: VerifiedDeployment
    candidate: dict
    pipeline: object
    model: object

    @property
    def model_id(self):
        return self.candidate["model_id"]

    def features(self, texts):
        x = self.pipeline.transform(texts)
        if sparse.issparse(x):
            if self.candidate["family"] != "traditional_ml":
                raise DeploymentError("Scratch DNN must use dense features.")
            x=x.tocsr().astype(np.float32,copy=False)
            x.eliminate_zeros()
            if not np.isfinite(x.data).all() or (x.data.size and x.data.min()<0):
                raise DeploymentError("Invalid sparse feature values.")
            zeros = np.asarray(x.getnnz(axis=1)==0)
        else:
            x=np.asarray(x,dtype=np.float32)
            if not np.isfinite(x).all():
                raise DeploymentError("Nonfinite feature values.")
            zeros=np.all(x==0,axis=1)
        if x.shape != (len(texts),self.candidate["feature_dimensions"]):
            raise DeploymentError("Live feature dimensions differ from frozen model.")
        return x, zeros

    def outputs(self, x):
        model=self.model
        k=len(self.context.labels)
        if self.candidate["family"]=="scratch_dnn":
            scores=np.asarray(model.predict_proba(x))
            pred=scores.argmax(axis=1)
            kind="predict_proba"
        else:
            pred=np.asarray(model.predict(x))
            if hasattr(model,"predict_proba"):
                scores=np.asarray(model.predict_proba(x))
                kind="predict_proba"
            elif hasattr(model,"decision_function"):
                scores=np.asarray(model.decision_function(x))
                if scores.ndim==1:
                    scores=np.column_stack((-scores,scores))
                kind="decision_function"
            else:
                raise DeploymentError("Frozen model no longer supports scoring.")
        if (kind!=self.candidate["score_kind"] or scores.shape!=(x.shape[0],k)
            or not np.isfinite(scores).all() or pred.shape!=(x.shape[0],)
            or not np.issubdtype(pred.dtype,np.integer) or np.any((pred<0)|(pred>=k))):
            raise DeploymentError("Prediction or score semantics differ from frozen model.")
        if kind=="predict_proba" and (scores.min()<-1e-7 or scores.max()>1+1e-7
                                     or not np.allclose(scores.sum(axis=1),1,atol=1e-5,rtol=0)):
            raise DeploymentError("Invalid probability distribution.")
        return pred,scores,kind

def load_predictor(context, model_id):
    if model_id not in context.model_ids:
        raise DeploymentError("Only validation-selected deployment roles are available.")
    c=context.candidates[model_id]
    hashes=context.plan["source_artifact_hashes"]
    # joblib can execute code: never accept a file from an end user. These
    # are locally generated, hash-verified, trusted project artifacts only.
    pipeline=joblib.load(verify_file(context.root,c["pipeline_path"],hashes))
    path=verify_file(context.root,c["model_path"],hashes)
    if c["family"]=="traditional_ml":
        fitted=joblib.load(path)
        model=fitted.named_steps["classifier"]
        if not np.array_equal(model.classes_,np.arange(len(context.labels))):
            raise DeploymentError("Frozen classifier class order mismatch.")
        if getattr(model,"n_features_in_",None)!=c["feature_dimensions"]:
            raise DeploymentError("Frozen classifier feature dimensions mismatch.")
    elif c["family"]=="scratch_dnn":
        model,meta=load_model(path)
        if (meta["label_order"]!=list(context.labels) or meta["representation"]!=c["feature_representation"]
            or meta["run_signature"]!=c["source_run_signature"] or meta["epoch"]!=c["best_epoch"]
            or model.layer_sizes[0]!=c["feature_dimensions"] or model.layer_sizes[-1]!=len(context.labels)
            or model.parameter_count()!=c["parameter_count"]):
            raise DeploymentError("DNN checkpoint metadata/architecture mismatch.")
    else:
        raise DeploymentError("Unsupported model family.")
    return Predictor(context,c,pipeline,model)

def prepare_input(raw):
    if not isinstance(raw,str) or not raw.strip():
        raise InputError("Enter a Hindi news headline or article.")
    if len(raw)>MAX_CHARS:
        raise InputError(f"Input exceeds the {MAX_CHARS:,}-character limit.")
    normalized=clean_text(raw)
    dev,latin,letters=script_statistics(normalized)
    if not normalized or dev==0:
        raise InputError("Enter Hindi in Devanagari script. Romanized Hindi and non-Hindi-only inputs are unsupported.")
    warnings=[]
    if len(normalized.split())<5:
        warnings.append("Very short input: the category may be unreliable.")
    if latin:
        warnings.append("Latin-script words detected; code-mixed text may be less reliable.")
    return normalized,warnings

def explain(predictor, normalized, target, score, limit=MAX_EXPLANATION_TERMS):
    """Delete all occurrences of each sampled token and re-score the target."""
    words=normalized.split()
    unique=list(dict.fromkeys(words))
    if len(unique)>limit:
        indices=np.linspace(0,len(unique)-1,limit,dtype=int)
        unique=[unique[i] for i in indices]
    terms=[]; variants=[]
    for word in unique:
        v=" ".join(w for w in words if w!=word)
        if v:
            terms.append(word);variants.append(v)
    if not variants:
        return []
    x,zeros=predictor.features(variants)
    _,scores,_=predictor.outputs(x)
    out=[{"token":term,"score_change":float(score-scores[i,target])}
         for i,term in enumerate(terms) if not zeros[i]]
    return sorted(out,key=lambda r:(-abs(r["score_change"]),r["token"]))

def predict_article(predictor, raw, with_explanation=True):
    t=time.perf_counter()
    normalized,warnings=prepare_input(raw)
    x,zero=predictor.features([normalized])
    elapsed=(time.perf_counter()-t)*1000
    base={"model_id":predictor.model_id,"word_count":len(normalized.split()),
          "warnings":warnings,"score_kind":predictor.candidate["score_kind"]}
    if zero[0]:
        return {**base,"status":"NO_FEATURES","predicted_label":None,"scores":[],
                "explanation":[],"inference_ms":elapsed,
                "warnings":warnings+["No usable features in the fitted representation; prediction withheld."]}
    pred,scores,kind=predictor.outputs(x)
    elapsed=(time.perf_counter()-t)*1000
    target=int(pred[0])
    row=scores[0]
    ranked=sorted(({"label":label,"score":float(row[i]),"predicted":i==target}
                   for i,label in enumerate(predictor.context.labels)),
                  key=lambda r:(-r["score"],r["label"]))
    return {**base,"status":"PREDICTED","predicted_label":predictor.context.labels[target],
            "scores":ranked,"inference_ms":elapsed,
            "explanation":explain(predictor,normalized,target,float(row[target])) if with_explanation else []}
