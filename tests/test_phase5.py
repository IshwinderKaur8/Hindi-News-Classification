"""Software fixtures only; not project data or research results."""
import json
import tempfile
import unittest
import hashlib
from pathlib import Path
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import GridSearchCV,StratifiedKFold,PredefinedSplit,ParameterGrid
from sklearn.naive_bayes import MultinomialNB

from src.data_validation import EXPECTED_LABELS,file_hash,write_json
from src.feature_extraction import DEFAULT_CONFIG
from src.ml_models import MODEL_IDS,make_estimator,search_grids,candidate_count
from src.ml_evaluation import SCORING,aggregate_candidates,evaluate_validation
from run_phase4 import run_phase4
from run_phase5 import (DEFAULT,validate_inputs,fit_fold_features,evaluate_grid_fold,
    load_checkpoint,run_phase5,verify_matrix_reproduction)

SMALL_FEATURE={**DEFAULT_CONFIG,"word_max_features":100,"char_max_features":150,
    "vocab_sample_size":22,"min_df":1,"max_df":1.0,
    "chi2_dims":[5,10],"svd_dims":[2,4],"svd_n_iter":2,"threads":1}
SMALL_ML={**DEFAULT,"profile":"compact","folds":2,"threads":1,"working_memory_mib":64}

def phase4_fixture(root):
    data=root/"dataset"/"processed"/"phase3"; meta=root/"dataset"/"metadata"; metrics=root/"results"/"metrics"/"phase3"
    for p in (data,meta,metrics):p.mkdir(parents=True)
    labels=sorted(EXPECTED_LABELS)
    tokens="वाहन व्यापार अपराध शिक्षा मनोरंजन स्वास्थ्य विदेश खेल राष्ट्रीय राजनीति तकनीक".split()
    files={}
    for split,n in (("train",4),("val",2),("test",2)):
        rows=[]
        for i,(label,word) in enumerate(zip(labels,tokens)):
            for j in range(n):
                tag="प्रशिक्षण" if split=="train" else ("मान्यता" if split=="val" else "परीक्षण")
                rows.append({"text":f"{word} {word} भारत समाचार {tag} नमूना {i} {j}","labels":label,"article_id":f"{split}-{i}-{j}","source":"synthetic test fixture"})
        df=pd.DataFrame(rows); path=data/f"{split}.csv"; df.to_csv(path,index=False)
        files[split]={"rows":len(df),"sha256":file_hash(path),"class_distribution":dict(Counter(df.labels))}
    write_json(meta/"phase3_summary.json",{"status":"READY_FOR_FEATURE_ENGINEERING","retained_exact_overlaps":0,
        "retained_near_duplicate_pairs":0,"missing_classes":{p:[] for p in files},"eda":{"warnings":[]},
        "output_files":files,"retained_total":sum(v["rows"] for v in files.values())})
    words=["भारत","और"]; digest=hashlib.sha256("\n".join(sorted(words)).encode("utf-8")).hexdigest()
    (metrics/"effective_stopwords.txt").write_text("\n".join(words)+"\n",encoding="utf-8")
    write_json(metrics/"stopwords_manifest.json",{"sha256":digest,"effective_word_count":len(words),"source":"synthetic test fixture"})
    report=run_phase4(root,SMALL_FEATURE)
    assert report["status"]=="READY_FOR_TRADITIONAL_ML"
    return files,report

class Phase5Tests(unittest.TestCase):
    def test_all_models_and_standard_grid(self):
        grids=search_grids()
        self.assertEqual(set(grids),set(MODEL_IDS))
        self.assertEqual(candidate_count(grids),28)
        for name in MODEL_IDS:
            for params in ParameterGrid(grids[name]):
                make_estimator(name,threads=1).set_params(**params)

    def test_standard_candidates_fit(self):
        rng=np.random.default_rng(42)
        x=sparse.csr_matrix(rng.random((44,30),dtype=np.float32))
        y=np.repeat(np.arange(11),4)
        for name,grid in search_grids().items():
            for params in ParameterGrid(grid):
                model=make_estimator(name,threads=1).set_params(**params).fit(x,y)
                self.assertEqual(len(model.predict(x[:2])),2)

    def test_fold_only_vocabulary(self):
        texts=["भारत शिक्षा","भारत खेल","शिक्षा समाचार","केवलमान्यता"]
        y=np.array([0,1,0,1])
        x,hold,_=fit_fold_features(SMALL_FEATURE,{"feature_id":"word_tfidf_unigram","reduction":None},(),
                                  texts,y,np.array([0,1,2]),np.array([3]))
        self.assertEqual(x.shape[0],3)
        self.assertEqual(hold.nnz,0)

    def test_grid_equivalence(self):
        x=sparse.csr_matrix([[2,0],[3,0],[4,0],[1,0],[0,2],[0,3],[0,4],[0,1]],dtype=np.float32)
        y=np.array([0,0,0,0,1,1,1,1])
        grid={"alpha":[.1,1.]}
        splits=list(StratifiedKFold(2,shuffle=True,random_state=42).split(x,y))
        standard=GridSearchCV(MultinomialNB(),grid,scoring=SCORING,cv=splits,refit=False).fit(x,y)
        rows=[]
        for i,(fit,hold) in enumerate(splits,1):
            both=sparse.vstack((x[fit],x[hold]),format="csr")
            joined=np.concatenate((y[fit],y[hold]))
            split=PredefinedSplit([-1]*len(fit)+[0]*len(hold))
            scores,warnings=evaluate_grid_fold("naive_bayes",grid,both,joined,split,i,SMALL_ML)
            self.assertFalse(warnings);rows+=scores
        table=aggregate_candidates(rows,2)
        for i,p in enumerate(standard.cv_results_["params"]):
            row=table[table.params_json==json.dumps(p,sort_keys=True,separators=(",",":"))].iloc[0]
            self.assertAlmostEqual(row.mean_macro_f1,standard.cv_results_["mean_test_macro_f1"][i])

    def test_invalid_incomplete_cv(self):
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            aggregate_candidates([{"model_id":"a","params_json":"{}","fold":1,
                "macro_f1":.9,"accuracy":.9,"weighted_f1":.9,"fit_seconds":1,"score_seconds":1}],2)

    def test_validation_probability_and_margin_auc(self):
        x=sparse.csr_matrix([[2,0,0],[3,0,0],[0,2,0],[0,3,0],[0,0,2],[0,0,3]],dtype=np.float32)
        y=np.array([0,0,1,1,2,2]); labels=["a","b","c"]
        for name in ("naive_bayes","linear_svm"):
            model=make_estimator(name,threads=1).fit(x,y)
            result,report,matrix,pred,scores,curves=evaluate_validation(model,x,y,labels)
            self.assertAlmostEqual(result["validation_accuracy"],1)
            self.assertAlmostEqual(result["validation_macro_ovr_auc"],1)
            self.assertEqual(matrix.shape,(3,3))
            self.assertEqual(len(curves),3)
            self.assertEqual(result["score_kind"],"predict_proba" if name=="naive_bayes" else "decision_function")

    def test_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"checkpoint.json"
            record={"signature":"sig","fold":1,"model_id":"naive_bayes","fit_ids_sha256":"a","holdout_ids_sha256":"b",
                    "rows":[{"model_id":"naive_bayes","fold":1,"params_json":'{"alpha":0.1}'}]}
            write_json(path,record)
            self.assertIsNotNone(load_checkpoint(path,"sig",1,"a","b","naive_bayes",{"alpha":[.1]}))
            with self.assertRaisesRegex(ValueError,"identity"):
                load_checkpoint(path,"changed",1,"a","b","naive_bayes",{"alpha":[.1]})
            with self.assertRaisesRegex(ValueError,"grid"):
                load_checkpoint(path,"sig",1,"a","b","naive_bayes",{"alpha":[.1,1.]})

    def test_full_phase5_fixture_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); inputs,phase4=phase4_fixture(root)
            result=run_phase5(root,SMALL_ML)
            self.assertEqual(result["status"],"READY_FOR_SCRATCH_DNN")
            self.assertEqual(result["cv_classifier_fits"],candidate_count(search_grids("compact"))*2)
            self.assertEqual(len(result["models"]),6)
            self.assertEqual(result["computed_model_fold_checkpoints"],12)
            val=pd.read_csv(root/"dataset"/"processed"/"phase3"/"val.csv")
            label_order=result["label_order"]
            for model in result["models"]:
                pipe=joblib.load(root/model["model_path"])
                preds=pipe.predict(val.text.tolist())
                saved=pd.read_csv(root/"results"/"metrics"/"phase5"/"validation_predictions"/f"{model['model_id']}.csv")
                self.assertEqual([label_order[i] for i in preds],saved.predicted_label.tolist())
            again=run_phase5(root,SMALL_ML)
            self.assertEqual(again["resumed_model_fold_checkpoints"],12)
            self.assertEqual(again["computed_model_fold_checkpoints"],0)
            self.assertEqual(again["best_model"]["model_id"],result["best_model"]["model_id"])
            for p in ("train","val","test"):
                self.assertEqual(file_hash(root/"dataset"/"processed"/"phase3"/f"{p}.csv"),inputs[p]["sha256"])
            self.assertTrue((root/"results"/"plots"/"phase5"/"01_validation_performance.png").is_file())
            path=root/"features"/"phase4"/"X_val_sparse.npz"
            with path.open("ab") as f:f.write(b"changed")
            with self.assertRaisesRegex(ValueError,"artifact fingerprint"):validate_inputs(root)

if __name__=="__main__":unittest.main()
