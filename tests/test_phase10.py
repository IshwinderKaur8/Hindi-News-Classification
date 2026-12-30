"""Inference, integrity, and Streamlit UI tests with disposable synthetic artifacts."""
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from importlib.metadata import version
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from src.dnn import DenseNeuralNetwork,save_model
from src.feature_extraction import TextFeatures,SVDPrefix,as_csr32
from src.final_evaluation import evaluate_scores
from src.preprocessing import clean_text
from src.data_validation import file_hash
from src.phase10_inference import (
    EXAMPLES, SUMMARY, PLAN, DeploymentError, InputError, MAX_CHARS,
    verify_deployment, load_predictor, predict_article, prepare_input,
)
from run_phase10 import run_phase10

def fixture(root):
    """Train small software-fixture models, then write the real Phase 9 schema."""
    labels=sorted(EXAMPLES);k=len(labels)
    texts=[clean_text(EXAMPLES[label]+" "+tag) for label in labels for tag in ("आज","समाचार")]
    y=np.repeat(np.arange(k),2)
    files={};artifacts={}
    def write(rel,value,means=artifacts):
        p=root/rel;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        if means is not None:means[rel]={"bytes":p.stat().st_size,"sha256":file_hash(p)}
        return p
    def record(rel,writer):
        p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);writer(p)
        files[rel]={"bytes":p.stat().st_size,"sha256":file_hash(p)}
        return rel
    def csv(rel,df):
        p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);df.to_csv(p,index=False)
        artifacts[rel]={"bytes":p.stat().st_size,"sha256":file_hash(p)}
    sparse_pipe=Pipeline([("features",TextFeatures(min_df=1,max_df=1.0))]).fit(texts,y)
    x=as_csr32(sparse_pipe.transform(texts))
    svm=LinearSVC(random_state=42).fit(x,y)
    traditional=Pipeline([*sparse_pipe.steps,("classifier",svm)])
    dense_pipe=Pipeline([("features",TextFeatures(min_df=1,max_df=1.0)),
                         ("reduce",SVDPrefix(n_components=8,max_rank=8))]).fit(texts,y)
    dense=dense_pipe.transform(texts)
    model=DenseNeuralNetwork([8,16,k],activation_name="sigmoid",initializer="xavier",seed=42)
    for _ in range(20):
        _,grads=model.loss_and_gradients(dense,y)
        for key,param in model.parameters().items():param-=.1*grads[key]
    ml="ml_linear_svm";dnn="dnn_reg_l2_1e-4";source_sig="fixture-dnn"
    sm=record("models/phase4/sparse.joblib",lambda p:joblib.dump(sparse_pipe,p))
    dm=record("models/phase4/dense.joblib",lambda p:joblib.dump(dense_pipe,p))
    sp=record("models/phase5/svm.joblib",lambda p:joblib.dump(traditional,p))
    dp=record("models/phase8/best.npz",lambda p:save_model(p,model,{"label_order":labels,
              "representation":"word_tfidf__svd_8","run_signature":source_sig,"epoch":20}))
    def candidate(mid,family,name,mp,pp,dimensions,representation,kind,epoch,params,f1):
        return {"model_id":mid,"family":family,"name":name,"group":"traditional_ml" if mid==ml else "regularization",
                "model_path":mp,"pipeline_path":pp,"feature_dimensions":dimensions,
                "feature_representation":representation,"score_kind":kind,"best_epoch":epoch,
                "parameter_count":params,"source_run_signature":source_sig,"validation_macro_f1":f1}
    c1=candidate(ml,"traditional_ml","Linear SVM",sp,sm,x.shape[1],"word_tfidf_unigram_bigram","decision_function",None,None,.93)
    c2=candidate(dnn,"scratch_dnn","Scratch DNN",dp,dm,8,"word_tfidf__svd_8","predict_proba",20,model.parameter_count(),.91)
    before=write("dataset/metadata/phase8_summary.json",{"fixture":True},None)
    plan={"format_version":1,"input_rows":{"train":22,"val":22,"test":22},
          "input_sha256":{"train":"synthetic","val":"synthetic","test":"synthetic"},
          "label_order":labels,"upstream_summary_sha256":{"dataset/metadata/phase8_summary.json":file_hash(before)},
          "source_artifact_hashes":files,"candidates":[c1,c2],
          "primary_ml_id":ml,"primary_dnn_id":dnn,"phase8_optimized_dnn_id":dnn,"validation_selected_deployment_id":ml,
          "runtime":{"packages":{p:version(p) for p in ("numpy","pandas","scikit-learn","scipy","joblib","threadpoolctl")}}}
    signature=hashlib.sha256(json.dumps(plan,sort_keys=True,allow_nan=False).encode()).hexdigest()
    plan["run_signature"]=signature
    write(PLAN,plan)
    manifest={"run_signature":signature,"selected_model":c1,"best_traditional":c1,"best_dnn":c2,
              "phase8_optimized_dnn":c2,"label_order":labels,"preprocessing":"src.preprocessing.clean_text",
              "model_and_feature_hashes":files}
    manifest_path=f"models/phase9/{signature}/deployment_manifest.json";write(manifest_path,manifest)
    metrics=f"results/metrics/phase9/{signature}"
    rows=[]
    for c,pred,scores in ((c1,svm.predict(x),svm.decision_function(x)),(c2,model.predict(dense),model.predict_proba(dense))):
        mid=c["model_id"];m,cm,per,roc=evaluate_scores(y,pred,scores,c["score_kind"],labels)
        r={**c,**{f"test_{a}":b for a,b in m.items()},"test_rows":len(y),
           "test_estimated_pipeline_predict_ms_per_article":0.0}
        rows.append(r);write(f"{metrics}/{mid}/test_metrics.json",r)
        csv(f"{metrics}/{mid}/per_class_metrics.csv",per)
        t=pd.DataFrame(cm,columns=labels);t.insert(0,"actual_label",labels)
        csv(f"{metrics}/{mid}/confusion_matrix.csv",t)
        csv(f"{metrics}/{mid}/roc_curves.csv",pd.concat([pd.DataFrame({"label":label,"fpr":point[0],"tpr":point[1]}) for label,point in roc.items()]))
    comparison=f"{metrics}/model_comparison.csv";csv(comparison,pd.DataFrame(rows))
    summary={**{key:plan[key] for key in ("run_signature","input_rows","input_sha256","label_order",
             "primary_ml_id","primary_dnn_id","phase8_optimized_dnn_id","validation_selected_deployment_id",
             "source_artifact_hashes","upstream_summary_sha256")},
             "status":"READY_FOR_STREAMLIT_APPLICATION","evaluation_plan":PLAN,"deployment_manifest":manifest_path,
             "models_evaluated":len(rows),"models":rows,"validation_selected_deployment":rows[0],
             "best_traditional_validation_selected":rows[0],"best_dnn_validation_selected":rows[1],
             "phase8_optimized_dnn":rows[1],"paired_bootstrap":{"intervals":{
                 "macro_f1_dnn_minus_ml":{"lower_95":-.1,"upper_95":.1},
                 "accuracy_dnn_minus_ml":{"lower_95":-.1,"upper_95":.1}}},
             "comparison_csv":comparison,"artifact_hashes":artifacts,"warnings":[],"limitations":["Synthetic fixture only."]}
    write(SUMMARY,summary,None)
    shutil.copy2(Path(__file__).resolve().parents[1]/"app_phase10.py",root/"app_phase10.py")
    return summary

class Phase10Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.summary=fixture(cls.root)
        cls.ctx=verify_deployment(cls.root)
        cls.models={mid:load_predictor(cls.ctx,mid) for mid in cls.ctx.model_ids}

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_validation_selection_and_order(self):
        self.assertEqual(self.ctx.default_id,"ml_linear_svm")
        self.assertEqual(tuple(sorted(EXAMPLES)),self.ctx.labels)
        self.assertEqual(set(self.models),{"ml_linear_svm","dnn_reg_l2_1e-4"})

    def test_input_validation(self):
        for text in ("","   ","<script>हिंदी</script>","hello world","1234","ह"* (MAX_CHARS+1)):
            with self.subTest(text=text[:20]),self.assertRaises(InputError):prepare_input(text)
        normalized,warnings=prepare_input("<b>भारत</b> और AI https://example.com")
        self.assertEqual(normalized,"भारत और ai");self.assertTrue(warnings)

    def test_sparse_prediction_and_explanation(self):
        model=self.models[self.ctx.default_id]
        output=predict_article(model,EXAMPLES["khel"])
        self.assertEqual(output["status"],"PREDICTED")
        self.assertEqual(output["predicted_label"],"khel")
        self.assertEqual(output["score_kind"],"decision_function")
        self.assertEqual(len(output["scores"]),11)
        self.assertTrue(output["explanation"])
        self.assertTrue(any(r["score"]<0 for r in output["scores"]))
        self.assertEqual(output["explanation"],predict_article(model,EXAMPLES["khel"])["explanation"])

    def test_dnn_probabilities(self):
        out=predict_article(self.models["dnn_reg_l2_1e-4"],EXAMPLES["business"])
        self.assertEqual(out["status"],"PREDICTED")
        self.assertEqual(out["score_kind"],"predict_proba")
        self.assertAlmostEqual(sum(r["score"] for r in out["scores"]),1.,places=5)
        self.assertTrue(all(0<=r["score"]<=1 for r in out["scores"]))
        self.assertEqual(len(out["scores"]),11)

    def test_unseen_vocabulary_abstains(self):
        for model in self.models.values():
            out=predict_article(model,"झञक्षत्रज्ञ")
            self.assertEqual(out["status"],"NO_FEATURES")
            self.assertIsNone(out["predicted_label"]);self.assertFalse(out["scores"])

    def test_missing_and_tampered_artifact(self):
        path=self.root/self.ctx.candidates[self.ctx.default_id]["model_path"]
        original=path.read_bytes()
        try:
            path.unlink()
            with self.assertRaises(DeploymentError):verify_deployment(self.root)
            path.write_bytes(original+b"x")
            with patch("joblib.load",side_effect=AssertionError("Must fail before loading")):
                with self.assertRaises(DeploymentError):verify_deployment(self.root)
        finally:path.write_bytes(original)

    def test_modified_plan(self):
        path=self.root/PLAN;original=path.read_bytes()
        try:
            path.write_bytes(original+b" ")
            with self.assertRaises(DeploymentError):verify_deployment(self.root)
        finally:path.write_bytes(original)

    def test_incomplete_status_and_role_mismatch(self):
        path=self.root/SUMMARY;original=path.read_bytes()
        try:
            for changes in ({"status":"RUNNING"},{"validation_selected_deployment_id":"dnn_reg_l2_1e-4"}):
                path.write_text(json.dumps({**self.summary,**changes}),encoding="utf-8")
                with self.assertRaises(DeploymentError):verify_deployment(self.root)
        finally:path.write_bytes(original)

    def test_preflight_no_training_or_corpus_access(self):
        snapshot={p:file_hash(p) for p in self.root.rglob("*") if p.is_file() and p.name!="phase10_summary.json"}
        with patch("sklearn.pipeline.Pipeline.fit",side_effect=AssertionError("Unexpected fit")), \
             patch("src.dnn.DenseNeuralNetwork.loss_and_gradients",side_effect=AssertionError("Unexpected training")), \
             patch("pandas.read_csv",side_effect=AssertionError("Unexpected CSV access")):
            report=run_phase10(self.root)
        self.assertEqual(report["status"],"READY_FOR_LOCAL_APPLICATION")
        self.assertEqual(len(report["smoke_tests"]),2)
        self.assertTrue((self.root/"dataset/metadata/phase10_summary.json").exists())
        self.assertEqual(snapshot,{p:file_hash(p) for p in snapshot})

    def test_metric_reports(self):
        mid=self.ctx.default_id
        df=self.ctx.metric_csv(mid,"per_class_metrics.csv")
        self.assertEqual(len(df),11)
        with self.assertRaises(DeploymentError):self.ctx.metric_csv(mid,"test_predictions.csv")

    def test_streamlit_ui(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Streamlit UI package not installed.")
        app=AppTest.from_file(str(self.root/"app_phase10.py"),default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Hindi News Classification" in t.value for t in app.title))
        app.text_area(key="news_input").set_value(EXAMPLES["khel"])
        app.checkbox[0].check()
        next(b for b in app.button if b.label=="Classify article").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Predicted category" in s.value for s in app.success))
        self.assertTrue(any("Model probability"==m.label for m in app.metric))
        self.assertTrue(any("Decision margin"==m.label for m in app.metric))
        app.radio[0].set_value("Evaluation").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Frozen independent-test" in s.value for s in app.subheader))
        app.radio[0].set_value("Deployment details").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Deployment and reproducibility" in s.value for s in app.subheader))

if __name__=="__main__":unittest.main()
