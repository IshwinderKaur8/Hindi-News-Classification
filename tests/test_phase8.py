"""Phase 8 tests: numerical derivatives, stopping, resume and sealed integration."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.dnn import DenseNeuralNetwork, save_model, load_model
from src.dnn_training import train_network
from src.optimizer_algorithms import Adam, make_optimizer, experiment_configs
from src.regularized_dnn import RegularizedNetwork
from src.tuning_training import train_tuned
from src.tuning_search import search_plan, anchor_config, config_key
from run_phase7 import save_optimizer_checkpoint, load_optimizer_checkpoint, run_phase7
from run_phase8 import run_phase8, retry_locked, epoch_prefixes
from run_phase4 import run_phase4
from run_phase6 import run_phase6
from src.data_validation import file_hash, write_json


class RegularizationTests(unittest.TestCase):
    def test_l1_l2_penalty_and_gradient(self):
        no=DenseNeuralNetwork([3,4,2],activation_name="tanh",dtype="float64")
        reg=RegularizedNetwork([3,4,2],activation_name="tanh",dtype="float64",l1=.03,l2=.05)
        x=np.array([[.3,.4,.5],[-.5,.2,.3]]);y=np.array([0,1])
        l0,g0=no.loss_and_gradients(x,y);l,g=reg.loss_and_gradients(x,y)
        self.assertAlmostEqual(l-l0,reg.penalty())
        for k,p in reg.parameters().items():
            expected=g0[k]+.03*np.sign(p)+.05*p if k.startswith("W") else g0[k]
            np.testing.assert_allclose(g[k],expected,atol=1e-12)

    def test_regularized_gradients_with_fixed_dropout(self):
        rng=np.random.default_rng(10);x=rng.normal(size=(5,3));y=np.array([0,1,2,0,1])
        m=RegularizedNetwork([3,4,3],activation_name="tanh",dtype="float64",l1=.001,l2=.01,dropout=.25)
        state=copy.deepcopy(m.dropout_rng.bit_generator.state)
        _,g=m.loss_and_gradients(x,y)
        eps=1e-6
        def obj():
            m.dropout_rng.bit_generator.state=copy.deepcopy(state)
            return m.loss_and_gradients(x,y)[0]
        for k,w in m.parameters().items():
            for idx in np.ndindex(w.shape):
                original=w[idx];w[idx]=original+eps;plus=obj();w[idx]=original-eps;minus=obj();w[idx]=original
                self.assertAlmostEqual((plus-minus)/(2*eps),g[k][idx],places=6)

    def test_dropout_inference_and_serialization(self):
        x=np.ones((5,4));y=np.arange(5)%3
        m=RegularizedNetwork([4,16,3],dropout=.5)
        p=m.predict_proba(x)
        a,ga=m.loss_and_gradients(x,y);b,gb=m.loss_and_gradients(x,y)
        self.assertTrue(any(not np.array_equal(ga[k],gb[k]) for k in ga))
        np.testing.assert_array_equal(m.predict_proba(x),p)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"weights.npz";save_model(path,m)
            reloaded,_=load_model(path);np.testing.assert_array_equal(reloaded.predict_proba(x),p)

    def test_inverted_dropout_scaling(self):
        # One hidden layer, positive constant pre-activation, identity-like positive ReLU.
        m=RegularizedNetwork([1,1,2],dropout=.5,dtype="float64")
        m.parameters()["W0"][:]=1;m.parameters()["W1"][:]=0
        x=np.ones((10000,1));y=np.zeros(len(x),dtype=int)
        _,g=m.loss_and_gradients(x,y)
        # At zero logits delta=(-0.5,0.5); expected hidden activation remains 1.
        self.assertAlmostEqual(float(g["W1"][0,0]),-.5,delta=.02)

    def test_no_reg_parity(self):
        x=np.random.default_rng(5).normal(size=(19,4)).astype(np.float32);y=np.arange(19)%3
        with threadpool_limits(1):
            a=train_network(DenseNeuralNetwork([4,8,3]),Adam(.001),x,y,x,y,epochs=4,batch_size=7)
            b=train_tuned(RegularizedNetwork([4,8,3]),Adam(.001),x,y,x,y,epochs=4,batch_size=7)
        for k in a["final_state"]:np.testing.assert_array_equal(a["final_state"][k],b["final_state"][k])
        self.assertEqual(a["best_epoch"],b["best_epoch"])

    def test_early_stopping(self):
        x=np.eye(3).repeat(3,axis=0);y=np.arange(9)%3
        m=RegularizedNetwork([3,4,3])
        a=train_tuned(m,Adam(.001),x,y,x,y,epochs=10,batch_size=3,early_stopping=True,patience=2,min_delta=10.)
        self.assertEqual(a["history"][-1]["epoch"],2)
        self.assertTrue(a["early_stopped"])
        best=min(a["history"],key=lambda r:(r["validation_loss"],-r["validation_macro_f1"],r["epoch"]))
        self.assertEqual(a["best_epoch"],best["epoch"])

    def test_resume_with_dropout_and_adam(self):
        x=np.random.default_rng(7).normal(size=(19,4)).astype(np.float32);y=np.arange(19)%3
        def model():return RegularizedNetwork([4,8,3],dropout=.25,l2=.001)
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(1):
            cp=Path(tmp)/"cp.npz"
            a=train_tuned(model(),Adam(.001),x,y,x,y,epochs=5,batch_size=7)
            train_tuned(model(),Adam(.001),x,y,x,y,epochs=2,batch_size=7,
                        checkpoint_callback=lambda s:save_optimizer_checkpoint(cp,s,"sig","trial"))
            b=train_tuned(model(),Adam(.001),x,y,x,y,epochs=5,batch_size=7,
                          resume=load_optimizer_checkpoint(cp,"sig","trial"))
            for k in a["final_state"]:np.testing.assert_array_equal(a["final_state"][k],b["final_state"][k])
            self.assertEqual(a["best_epoch"],b["best_epoch"])
            self.assertEqual(a["optimizer_state"]["updates"],b["optimizer_state"]["updates"])

    def test_retry_temporary_permission_error(self):
        calls=[]
        def work():
            calls.append(1)
            if len(calls)<3:raise PermissionError("test transient lock")
            return "ok"
        self.assertEqual(retry_locked(work,attempts=3,delay=0),"ok")
        self.assertEqual(len(calls),3)

    def test_invalid_regularization(self):
        for kw in ({"l1":-1},{"l2":float("nan")},{"dropout":1}):
            with self.assertRaises(ValueError):RegularizedNetwork([2,3,2],**kw)

    def test_plan_all_suggested_factors(self):
        configs=experiment_configs(100,128,.01)
        p7={"optimizer_experiments":[{**c,"validation_macro_f1":.9 if c["optimizer"]=="adam" else .8,"validation_loss":.3} for c in configs],
            "optimizer_configs":configs,"network_config":{"layer_sizes":[256,128,64,32,11],"activation_name":["relu"]*3,"initializer":"he"}}
        anchor,_=anchor_config(p7);plan,groups=search_plan(anchor,p7)
        self.assertLessEqual(len(plan),30)
        self.assertEqual({r["value"] for r in groups["depth"]},{"1","2","3","4"})
        self.assertEqual({r["value"] for r in groups["width"]},{"16","32","64","128"})
        self.assertEqual({r["value"] for r in groups["activation"]},{"sigmoid","tanh","relu","leaky_relu"})
        self.assertEqual({r["value"] for r in groups["initialization"]},{"random","xavier","he"})
        self.assertEqual(len(groups["learning_rate"]),4);self.assertEqual(len(groups["batch_size"]),4)
        self.assertEqual(len(groups["optimizer"]),4);self.assertEqual(len(groups["momentum"]),3)
        self.assertTrue(all(config_key(v)==k for k,v in plan.items()))

    def test_epoch_budget_prefix(self):
        h=pd.DataFrame({"epoch":[0,1,2,3,4],"validation_macro_f1":[.2,.5,.8,.7,.8],
                        "validation_loss":[1,.9,.5,.4,.6],"parameter_updates":[0,2,4,6,8],
                        "cumulative_update_seconds":[0,1,2,3,4]})
        a=epoch_prefixes(h,[2,4])
        self.assertEqual([r["best_epoch"] for r in a],[2,2])
        self.assertEqual(a[-1]["parameter_updates"],8)


class IntegrationTests(unittest.TestCase):
    def test_sealed_end_to_end(self):
        from test_phase4 import fixture, SMALL
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);original=fixture(root);p4=run_phase4(root,SMALL)
            write_json(root/"dataset/metadata/phase5_summary.json",{
                "status":"READY_FOR_SCRATCH_DNN","input_rows":p4["input_rows"],"input_sha256":p4["input_sha256"],
                "label_order":p4["label_order"],"phase4_feature_recipe":json.loads((root/"models/phase4/feature_recipes.json").read_text())["sparse"],
                "warnings":[]})
            p6=run_phase6(root,{"epochs":2,"hidden":[8],"batch_size":12,"threads":1})
            p7=run_phase7(root,threads=1);self.assertEqual(p7["status"],"READY_FOR_HYPERPARAMETER_TUNING")
            p7_path=root/"dataset/metadata/phase7_summary.json";p7_hash=file_hash(p7_path)
            read=pd.read_csv
            def guarded(path,*args,**kw):
                if isinstance(path,(str,Path)) and Path(path).name=="test.csv":raise AssertionError("Test parsing prohibited")
                return read(path,*args,**kw)
            with patch("pandas.read_csv",side_effect=guarded):
                r=run_phase8(root,screen_epochs=2,epoch_budgets=(2,3,4),threads=1)
                self.assertEqual(r["status"],"READY_FOR_FINAL_EVALUATION")
                self.assertEqual(len(r["regularization_experiments"]),10)
                self.assertEqual(len(r["epoch_budget_comparison"]),3)
                self.assertAlmostEqual(r["anchor_reproduction"]["difference"],0.)
                self.assertGreaterEqual(r["best_dnn"]["validation_macro_f1"],r["best_tuned"]["validation_macro_f1"])
                self.assertEqual(r["best_dnn"]["initial_parameter_sha256"],r["regularization_experiments"][0]["initial_parameter_sha256"])
                for row in r["regularization_experiments"]:
                    self.assertEqual(row["initial_parameter_sha256"],r["regularization_experiments"][0]["initial_parameter_sha256"])
                for name,item in r["artifact_hashes"].items():self.assertEqual(file_hash(root/name),item["sha256"])
                self.assertEqual(file_hash(p7_path),p7_hash)
                for name,item in original.items():
                    self.assertEqual(file_hash(root/"dataset/processed/phase3"/f"{name}.csv"),item["sha256"])
                changed=root/p6["best_dnn"]["feature_files"]["X_val"]
                with changed.open("ab") as f:f.write(b"x")
                with self.assertRaisesRegex(ValueError,"Missing or changed upstream artifact"):
                    run_phase8(root,screen_epochs=2,epoch_budgets=(2,3,4),threads=1)
