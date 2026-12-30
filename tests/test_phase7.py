"""Phase 7 unit and integration tests. Synthetic data only."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.optimizer_algorithms import (OPTIMIZER_IDS, Momentum, RMSProp, Adam,
                                       make_optimizer, experiment_configs)
from src.dnn import DenseNeuralNetwork
from src.dnn_training import train_network
from src.data_validation import file_hash, write_json
from run_phase7 import run_phase7, save_optimizer_checkpoint, load_optimizer_checkpoint, stability
from run_phase4 import run_phase4
from run_phase6 import run_phase6


class OptimizerTests(unittest.TestCase):
    def test_gd_variants(self):
        for name in OPTIMIZER_IDS[:3]:
            p={"w":np.array([2.,3.])};o=make_optimizer(name,.1)
            o.step(p,{"w":np.array([1.,-2.])})
            np.testing.assert_allclose(p["w"],[1.9,3.2]);self.assertEqual(o.updates,1)

    def test_momentum_two_steps(self):
        p={"w":np.array([2.,3.])};o=Momentum(.1,.9)
        o.step(p,{"w":np.array([1.,-2.])})
        o.step(p,{"w":np.array([3.,1.])})
        np.testing.assert_allclose(p["w"],[1.51,3.28],atol=1e-12)
        np.testing.assert_allclose(o.buffers["velocity"]["w"],[-.39,.08])

    def test_rmsprop_two_steps(self):
        p={"w":np.array([2.,3.])};o=RMSProp(.01,.9,1e-8)
        w=p["w"].copy();s=np.zeros(2)
        for grad in (np.array([1.,-2.]),np.array([3.,1.])):
            s=.9*s+.1*grad**2;w-=.01*grad/(np.sqrt(s)+1e-8);o.step(p,{"w":grad})
        np.testing.assert_allclose(p["w"],w,rtol=1e-12)
        np.testing.assert_allclose(o.buffers["square"]["w"],s)

    def test_adam_bias_correction(self):
        p={"w":np.array([2.,3.])};o=Adam(.001)
        w=p["w"].copy();m=np.zeros(2);v=np.zeros(2)
        for t,grad in enumerate((np.array([1.,-2.]),np.array([3.,1.])),1):
            m=.9*m+.1*grad;v=.999*v+.001*grad**2
            w-=.001*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
            o.step(p,{"w":grad})
        np.testing.assert_allclose(p["w"],w,rtol=1e-12)
        self.assertEqual(o.updates,2)

    def test_state_independent_per_parameter(self):
        o=Adam();p={"w":np.array([1.,2.]),"b":np.array([3.,4.])}
        o.step(p,{"w":np.array([1.,2.]),"b":np.array([3.,4.])})
        self.assertFalse(np.shares_memory(o.buffers["first"]["w"],o.buffers["first"]["b"]))
        state=o.state_dict()
        state["buffers"]["first"]["w"][:]=0
        self.assertNotEqual(o.buffers["first"]["w"][0],0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):Adam(beta2=1)
        with self.assertRaises(ValueError):RMSProp(epsilon=0)
        with self.assertRaises(ValueError):Momentum(learning_rate=-1)
        p={"w":np.array([1.])};o=Adam()
        with self.assertRaises(FloatingPointError):o.step(p,{"w":np.array([np.nan])})
        self.assertEqual(o.updates,0)

    def test_experiment_budgets(self):
        configs=experiment_configs(23245,128,.01)
        self.assertEqual([c["optimizer"] for c in configs],list(OPTIMIZER_IDS))
        self.assertEqual([c["batch_size"] for c in configs],[23245,1,128,128,128,128])
        self.assertTrue(all(c["learning_rate"]==.002 for c in experiment_configs(9,4,.01,.002)))

    def test_resume_and_updates_all_optimizers(self):
        rng=np.random.default_rng(91);x=rng.normal(size=(19,4)).astype(np.float32);y=np.arange(19)%3
        def model():return DenseNeuralNetwork([4,8,3])
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(1):
            for s in experiment_configs(len(x),7,.01):
                name=s["optimizer"];batch=s["batch_size"]
                def opt():return make_optimizer(name,s["learning_rate"],**s["hyperparameters"])
                full=train_network(model(),opt(),x,y,x,y,epochs=4,batch_size=batch)
                cp=Path(tmp)/f"{name}.npz"
                train_network(model(),opt(),x,y,x,y,epochs=2,batch_size=batch,
                              checkpoint_callback=lambda state:save_optimizer_checkpoint(cp,state,"sig",name))
                resume=load_optimizer_checkpoint(cp,"sig",name)
                actual=train_network(model(),opt(),x,y,x,y,epochs=4,batch_size=batch,resume=resume)
                for k in full["final_state"]:
                    np.testing.assert_array_equal(full["final_state"][k],actual["final_state"][k])
                self.assertEqual(full["best_epoch"],actual["best_epoch"])
                self.assertEqual(actual["optimizer_state"]["updates"],4*((len(x)+batch-1)//batch))
                with self.assertRaises(ValueError):load_optimizer_checkpoint(cp,"different",name)

    def test_stability_thresholds(self):
        h=pd.DataFrame({"epoch":[0,1,2,3],"validation_loss":[2,1,.8,.9],
                        "validation_macro_f1":[.1,.5,.85,.8],"parameter_updates":[0,1,2,3],
                        "cumulative_update_seconds":[0.,1.,2.,3.]})
        s=stability(h,.8,.95)
        self.assertEqual(s["first_epoch_at_target"],2)
        self.assertIsNone(s["first_epoch_at_phase6_baseline"])
        self.assertEqual(s["validation_loss_increase_epochs"],1)


class IntegrationTests(unittest.TestCase):
    def test_full_pipeline_and_sealed_test(self):
        from test_phase4 import fixture, SMALL
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);original=fixture(root);p4=run_phase4(root,SMALL)
            write_json(root/"dataset/metadata/phase5_summary.json",{
                "status":"READY_FOR_SCRATCH_DNN","input_rows":p4["input_rows"],"input_sha256":p4["input_sha256"],
                "label_order":p4["label_order"],"phase4_feature_recipe":json.loads((root/"models/phase4/feature_recipes.json").read_text())["sparse"],
                "warnings":[]})
            p6=run_phase6(root,{"epochs":2,"hidden":[8],"batch_size":12,"threads":1})
            self.assertEqual(p6["status"],"READY_FOR_OPTIMIZER_COMPARISON")
            p6_path=root/"dataset/metadata/phase6_summary.json";p6_hash=file_hash(p6_path)
            read=pd.read_csv
            def guarded(path,*args,**kwargs):
                if isinstance(path,(str,Path)) and Path(path).name=="test.csv":
                    raise AssertionError("Phase 7 must never parse test.csv")
                return read(path,*args,**kwargs)
            with patch("pandas.read_csv",side_effect=guarded):
                result=run_phase7(root,threads=1)
                self.assertEqual(result["status"],"READY_FOR_HYPERPARAMETER_TUNING")
                self.assertEqual(len(result["optimizer_experiments"]),6)
                self.assertEqual(result["initial_parameter_sha256"],p6["initial_parameter_sha256"])
                self.assertAlmostEqual(result["baseline_reproduction"]["difference"],0.)
                for row in result["optimizer_experiments"]:
                    self.assertEqual(row["examples_seen"],88)
                    self.assertEqual(row["parameter_updates"],2*((44+row["batch_size"]-1)//row["batch_size"]))
                for name,item in result["artifact_hashes"].items():
                    self.assertEqual(file_hash(root/name),item["sha256"])
                repeated=run_phase7(root,threads=1)
                self.assertEqual(repeated["best_optimizer"]["optimizer"],result["best_optimizer"]["optimizer"])
                for a,b in zip(result["optimizer_experiments"],repeated["optimizer_experiments"]):
                    self.assertEqual(a["validation_macro_f1"],b["validation_macro_f1"])
                self.assertEqual(file_hash(p6_path),p6_hash)
                for name,item in original.items():
                    self.assertEqual(file_hash(root/"dataset/processed/phase3"/f"{name}.csv"),item["sha256"])
                # Changed feature file must fail even if it is still syntactically an NPY.
                changed=root/p6["best_dnn"]["feature_files"]["X_val"]
                with changed.open("ab") as f:f.write(b"x")
                with self.assertRaisesRegex(ValueError,"Missing or changed upstream artifact"):
                    run_phase7(root,threads=1)
