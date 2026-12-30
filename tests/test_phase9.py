"""Independent-test evaluator unit and synthetic integration tests."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score
from scipy import sparse
from src.final_evaluation import (matrix_counts,evaluate_scores,zero_rows,prediction_table,error_tables,
                                  paired_stratified_bootstrap)
from run_phase9 import run_phase9,freeze_plan
from run_phase5 import run_phase5
from run_phase6 import run_phase6
from run_phase7 import run_phase7
from run_phase8 import run_phase8
from src.data_validation import file_hash

class MetricTests(unittest.TestCase):
    def setUp(self):
        self.y=np.array([0,1,2,0,1,2])
        self.p=np.array([[.8,.1,.1],[.1,.8,.1],[.2,.6,.2],[.5,.4,.1],[.2,.7,.1],[.1,.2,.7]])
        self.pred=self.p.argmax(1);self.labels=["a","b","c"]

    def test_metrics_probabilities(self):
        m,cm,per,curves=evaluate_scores(self.y,self.pred,self.p,"predict_proba",self.labels)
        self.assertAlmostEqual(m["accuracy"],accuracy_score(self.y,self.pred))
        self.assertAlmostEqual(m["macro_f1"],f1_score(self.y,self.pred,average="macro"))
        self.assertAlmostEqual(m["roc_auc_ovr_macro"],roc_auc_score(self.y,self.p,multi_class="ovr"))
        self.assertEqual(cm.sum(),len(self.y));self.assertEqual(len(per),3);self.assertEqual(len(curves),3)
        self.assertGreater(m["categorical_log_loss"],0)

    def test_margin_not_probability(self):
        m,_,_,_=evaluate_scores(self.y,self.pred,self.p*5-1,"decision_function",self.labels)
        self.assertIsNone(m["categorical_log_loss"]);self.assertIsNone(m["ece_10_bin"])
        self.assertIsNone(m["brier_multiclass"])

    def test_bad_probability_and_labels(self):
        with self.assertRaises(ValueError):evaluate_scores(self.y,self.pred,self.p*2,"predict_proba",self.labels)
        with self.assertRaises(ValueError):matrix_counts(self.y,np.array([0,1,2,3,1,2]),3)

    def test_zero_rows(self):
        x=np.array([[0,0],[1,0],[0,2]])
        np.testing.assert_array_equal(zero_rows(x),[True,False,False])
        np.testing.assert_array_equal(zero_rows(sparse.csr_matrix(x)),[True,False,False])

    def test_error_tables(self):
        test=pd.DataFrame({"article_id":[f"id{i}" for i in range(6)],"text":["भारत शिक्षा","भारत समाचार"]*3})
        tab=prediction_table(test,self.y,self.pred,self.p,"predict_proba",self.labels,np.zeros(6,dtype=bool))
        errors,pairs,bins,flags,sample=error_tables(tab)
        self.assertEqual(len(errors),1);self.assertEqual(pairs.errors.sum(),1)
        self.assertEqual(bins.support.sum(),6);self.assertEqual(len(sample),1)
        self.assertNotIn("text",tab.columns)
        self.assertIn("manual_reason",errors.columns)

    def test_no_errors(self):
        test=pd.DataFrame({"article_id":[f"id{i}" for i in range(6)],"text":["भारत समाचार"]*6})
        tab=prediction_table(test,self.y,self.y,np.eye(3)[self.y],"predict_proba",self.labels,np.zeros(6,dtype=bool))
        errors,pairs,bins,flags,sample=error_tables(tab)
        self.assertEqual(len(errors),0);self.assertEqual(len(pairs),0);self.assertEqual(len(sample),0)

    def test_paired_bootstrap(self):
        b=paired_stratified_bootstrap(self.y,self.pred,self.pred,3,repeats=25)
        for k in ("accuracy_dnn_minus_ml","macro_f1_dnn_minus_ml"):
            self.assertEqual(b[k],{"lower_95":0.,"upper_95":0.})
        self.assertEqual(b,paired_stratified_bootstrap(self.y,self.pred,self.pred,3,repeats=25))

    def test_frozen_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p={"run_signature":"fixed","candidates":["a"]}
            path=freeze_plan(root,p)
            self.assertEqual(freeze_plan(root,p),path)
            with self.assertRaisesRegex(ValueError,"already frozen"):freeze_plan(root,{**p,"candidates":["b"]})
            self.assertEqual(json.loads(path.read_text()),p)

class IntegrationTests(unittest.TestCase):
    def test_end_to_end_real_training_fixture(self):
        from test_phase5 import phase4_fixture,SMALL_ML
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);files,p4=phase4_fixture(root)
            p5=run_phase5(root,SMALL_ML);self.assertEqual(p5["status"],"READY_FOR_SCRATCH_DNN")
            p6=run_phase6(root,{"epochs":2,"hidden":[8],"batch_size":12,"threads":1})
            p7=run_phase7(root,threads=1)
            p8=run_phase8(root,screen_epochs=2,epoch_budgets=(2,3,4),threads=1)
            self.assertEqual(p8["status"],"READY_FOR_FINAL_EVALUATION")
            before={f: file_hash(root/f) for f in [f"dataset/metadata/phase{i}_summary.json" for i in range(3,9)]}
            read=pd.read_csv;test_reads=[]
            def guarded(path,*args,**kw):
                if isinstance(path,(Path,str)) and Path(path).name=="test.csv":
                    plan=root/"dataset/metadata/phase9_evaluation_plan.json"
                    self.assertTrue(plan.is_file(),"Test read before freeze")
                    test_reads.append(path)
                return read(path,*args,**kw)
            with patch("pandas.read_csv",side_effect=guarded),patch("sklearn.pipeline.Pipeline.fit",side_effect=AssertionError("No fitting allowed")),patch("src.dnn.DenseNeuralNetwork.loss_and_gradients",side_effect=AssertionError("No backprop on test")):
                result=run_phase9(root,threads=1)
            self.assertEqual(result["status"],"READY_FOR_STREAMLIT_APPLICATION")
            self.assertEqual(result["models_evaluated"],6+len(p6["representation_experiments"])+6+10)
            self.assertEqual(len(test_reads),1)
            self.assertEqual(result["input_rows"]["test"],22)
            self.assertEqual(sum(result["paired_correctness"].values()),22)
            for r in result["models"]:
                self.assertEqual(r["test_rows"],22)
                self.assertTrue(0<=r["test_macro_f1"]<=1)
                if r["model_id"]=="ml_linear_svm":self.assertIsNone(r["test_categorical_log_loss"])
            for name,item in result["artifact_hashes"].items():self.assertEqual(file_hash(root/name),item["sha256"])
            for f,h in before.items():self.assertEqual(file_hash(root/f),h)
            for split,entry in files.items():
                self.assertEqual(file_hash(root/"dataset/processed/phase3"/f"{split}.csv"),entry["sha256"])
            plan=json.loads((root/result["evaluation_plan"]).read_text())
            self.assertEqual(result["validation_selected_deployment_id"],plan["validation_selected_deployment_id"])
            self.assertEqual(plan["primary_ml_id"],"ml_"+p5["best_model"]["model_id"])
            # Verify retry reuses exactly the saved predictions and does not reselect.
            with patch("run_phase9.infer_classifier",side_effect=AssertionError("Expected cached predictions")),patch("run_phase9.infer_dnn",side_effect=AssertionError("Expected cached predictions")):
                repeated=run_phase9(root,threads=1)
            self.assertEqual(repeated["validation_selected_deployment_id"],result["validation_selected_deployment_id"])
            self.assertEqual([r["test_macro_f1"] for r in repeated["models"]],[r["test_macro_f1"] for r in result["models"]])
