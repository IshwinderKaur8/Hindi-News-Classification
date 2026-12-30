"""Scratch implementation tests; all fixtures are synthetic and contain no real news."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score
from threadpoolctl import threadpool_limits

from src.dnn import (DenseNeuralNetwork, softmax, categorical_cross_entropy,
                     gradient_check_suite, save_model, load_model)
from src.optimizers import GradientDescent
from src.dnn_training import evaluate, minibatches, train_network
from run_phase6 import run_phase6, read_checkpoint, save_checkpoint
from run_phase4 import run_phase4
from src.data_validation import file_hash, write_json

class ScratchTests(unittest.TestCase):
    def test_all_manual_gradients(self):
        checks=gradient_check_suite()
        self.assertEqual(len(checks),12)
        self.assertTrue(all(x["passed"] for x in checks),checks)

    def test_softmax_stability_and_ce(self):
        z=np.array([[10000.,-10000.,0.],[-10000.,10000.,0.]])
        p=softmax(z)
        np.testing.assert_allclose(p.sum(axis=1),1.)
        self.assertTrue(np.isfinite(categorical_cross_entropy(z,np.array([1,0]))))

    def test_label_encodings_equivalent(self):
        m=DenseNeuralNetwork([4,6,3],dtype="float64")
        x=np.arange(24).reshape(6,4)/10;y=np.arange(6)%3
        l,g=m.loss_and_gradients(x,y)
        ll,gg=m.loss_and_gradients(x,np.eye(3)[y])
        self.assertEqual(l,ll)
        for k in g:np.testing.assert_array_equal(g[k],gg[k])

    def test_initialization_and_determinism(self):
        for init,std in [("he",np.sqrt(2/200)),("xavier",np.sqrt(2/500)),("random",.01)]:
            a=DenseNeuralNetwork([200,300,3],initializer=init)
            b=DenseNeuralNetwork([200,300,3],initializer=init)
            np.testing.assert_array_equal(a.parameters()["W0"],b.parameters()["W0"])
            self.assertAlmostEqual(float(a.parameters()["W0"].std())/std,1.,places=2)

    def test_gradient_descent(self):
        w={"W":np.array([2.,3.])}
        o=GradientDescent(.1);o.step(w,{"W":np.array([1.,-2.])})
        np.testing.assert_allclose(w["W"],[1.9,3.2])
        self.assertEqual(o.updates,1)

    def test_minibatches_include_remainder(self):
        batches=list(minibatches(13,5,np.random.default_rng(42)))
        self.assertEqual([len(b) for b in batches],[5,5,3])
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)),np.arange(13))

    def test_metrics_vs_sklearn(self):
        m=DenseNeuralNetwork([3,4,3]);x=np.eye(3).repeat(3,axis=0);y=np.arange(9)%3
        metrics,cm,_,pred,p=evaluate(m,x,y,2,True)
        self.assertAlmostEqual(metrics["accuracy"],accuracy_score(y,pred))
        self.assertAlmostEqual(metrics["macro_f1"],f1_score(y,pred,average="macro",labels=[0,1,2],zero_division=0))
        self.assertEqual(cm.sum(),9);np.testing.assert_allclose(p.sum(1),1.,atol=1e-6)

    def test_fit_and_serialization(self):
        rng=np.random.default_rng(9);y=np.repeat(np.arange(3),30)
        x=np.eye(3)[y].astype(np.float32)+rng.normal(0,.03,size=(90,3)).astype(np.float32)
        m=DenseNeuralNetwork([3,12,3])
        with threadpool_limits(1):
            result=train_network(m,GradientDescent(.1),x,y,x,y,epochs=20,batch_size=15)
        self.assertGreater(result["history"][-1]["train_accuracy"],.95)
        self.assertLess(result["history"][-1]["train_loss"],result["history"][0]["train_loss"])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"model.npz";save_model(path,m,{"labels":["a","b","c"]})
            reloaded,meta=load_model(path)
            np.testing.assert_array_equal(m.predict_proba(x),reloaded.predict_proba(x))
            self.assertEqual(meta["labels"],["a","b","c"])

    def test_resume_is_identical(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(23,4)).astype(np.float32);y=np.arange(23)%3
        def model():return DenseNeuralNetwork([4,8,3])
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(1):
            path=Path(tmp)/"cp.npz"
            full=train_network(model(),GradientDescent(.03),x,y,x,y,epochs=5,batch_size=7)
            train_network(model(),GradientDescent(.03),x,y,x,y,epochs=2,batch_size=7,
                          checkpoint_callback=lambda s:save_checkpoint(path,s,"sig","rep"))
            resumed=train_network(model(),GradientDescent(.03),x,y,x,y,epochs=5,batch_size=7,
                                  resume=read_checkpoint(path,"sig","rep"))
            for k in full["final_state"]:
                np.testing.assert_array_equal(full["final_state"][k],resumed["final_state"][k])
            self.assertEqual(full["best_epoch"],resumed["best_epoch"])
            self.assertEqual(full["optimizer_state"],resumed["optimizer_state"])


class IntegrationTests(unittest.TestCase):
    def test_phase6_pipeline_and_sealed_test(self):
        # Reuse the actual Phase 4 synthetic fixture. This is not the real corpus.
        from test_phase4 import fixture, SMALL
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);files=fixture(root)
            phase4=run_phase4(root,SMALL)
            self.assertEqual(phase4["status"],"READY_FOR_TRADITIONAL_ML")
            # Synthetic upstream Phase 5 summary only; Phase 6 does not use its fitted classifiers.
            write_json(root/"dataset/metadata/phase5_summary.json",{
                "status":"READY_FOR_SCRATCH_DNN","input_rows":phase4["input_rows"],
                "input_sha256":phase4["input_sha256"],"label_order":phase4["label_order"],
                "phase4_feature_recipe":json.loads((root/"models/phase4/feature_recipes.json").read_text())["sparse"],"warnings":[]})
            config={"epochs":2,"hidden":[8],"batch_size":12,"threads":1}
            real_read=pd.read_csv
            def guarded_read(path,*args,**kwargs):
                if isinstance(path,(str,Path)) and Path(path).name=="test.csv":
                    raise AssertionError("Test CSV must never be parsed in Phase 6")
                return real_read(path,*args,**kwargs)
            with patch("pandas.read_csv",side_effect=guarded_read):
                baseline=run_phase6(root,config,baseline_only=True)
                self.assertEqual(baseline["status"],"BASELINE_READY_ABLATIONS_PENDING")
                done=run_phase6(root,config)
                self.assertEqual(done["run_signature"],baseline["run_signature"])
                self.assertEqual(done["status"],"READY_FOR_OPTIMIZER_COMPARISON")
                self.assertGreaterEqual(len(done["representation_experiments"]),3)
                self.assertEqual(done["gradient_check_status"],"PASS")
                self.assertEqual(done["best_dnn"]["dimensions"],phase4["best_dense"]["dimensions"])
                for name,item in done["artifact_hashes"].items():
                    self.assertEqual(file_hash(root/name),item["sha256"])
                for name,item in files.items():
                    self.assertEqual(file_hash(root/"dataset/processed/phase3"/f"{name}.csv"),item["sha256"])
                # Changed input cannot silently pass, including the still-sealed test.
                with (root/"dataset/processed/phase3/test.csv").open("ab") as f:f.write(b"\n")
                with self.assertRaisesRegex(ValueError,"hash differs"):
                    run_phase6(root,config)
