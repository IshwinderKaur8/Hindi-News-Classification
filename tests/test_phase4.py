import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from collections import Counter
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.data_validation import EXPECTED_LABELS, file_hash
from src.feature_extraction import (
    BASE_IDS, DEFAULT_CONFIG, TextFeatures, SVDPrefix, combine_features,
    discovery_indices, make_features, make_refit_pipeline, normalized_prefix,
)
from src.feature_evaluation import matrix_stats
from run_phase4 import run_phase4, verify_frozen, load_frozen_stopwords

SMALL={**DEFAULT_CONFIG,"word_max_features":100,"char_max_features":150,
       "vocab_sample_size":22,"min_df":1,"max_df":1.0,
       "chi2_dims":[5,10],"svd_dims":[2,4],"svd_n_iter":2,
       "probe_max_iter":2000,"threads":1}


def fixture(root):
    data=root/"dataset"/"processed"/"phase3"; meta=root/"dataset"/"metadata"; metrics=root/"results"/"metrics"/"phase3"
    for p in (data,meta,metrics): p.mkdir(parents=True)
    labels=sorted(EXPECTED_LABELS)
    category_words="वाहन व्यापार अपराध शिक्षा मनोरंजन स्वास्थ्य विदेश खेल राष्ट्रीय राजनीति तकनीक".split()
    files={}
    for split,n in (("train",4),("val",2),("test",2)):
        rows=[]
        for i,(label,word) in enumerate(zip(labels,category_words)):
            for j in range(n):
                tag="प्रशिक्षण" if split=="train" else ("सिर्फमान्यता" if split=="val" else "सिर्फपरीक्षण")
                rows.append({"text":f"{word} {word} भारत समाचार {tag} नमूना {i} {j}","labels":label,"article_id":f"{split}-{i}-{j}","source":"synthetic fixture"})
        df=pd.DataFrame(rows)
        path=data/f"{split}.csv"; df.to_csv(path,index=False,encoding="utf-8")
        files[split]={"rows":len(df),"sha256":file_hash(path),"class_distribution":dict(Counter(df.labels))}
    report={"status":"READY_FOR_FEATURE_ENGINEERING","retained_exact_overlaps":0,
            "retained_near_duplicate_pairs":0,"missing_classes":{p:[] for p in files},
            "eda":{"warnings":[]},"output_files":files,"retained_total":sum(v["rows"] for v in files.values())}
    (meta/"phase3_summary.json").write_text(json.dumps(report),encoding="utf-8")
    words=["भारत","और"]
    digest=hashlib.sha256("\n".join(sorted(words)).encode("utf-8")).hexdigest()
    (metrics/"effective_stopwords.txt").write_text("\n".join(words)+"\n",encoding="utf-8")
    (metrics/"stopwords_manifest.json").write_text(json.dumps({"sha256":digest,"effective_word_count":len(words),"source":"test fixture only"}),encoding="utf-8")
    return files


class Phase4Tests(unittest.TestCase):
    def test_hindi_word_tokenization_and_oov(self):
        est=TextFeatures(ngram_range=(1,1),min_df=1,max_df=1.0,vocab_sample_size=0)
        train=est.fit_transform(["किताबें शिक्षा", "भारत खेल"])
        self.assertIn("किताबें",est.get_feature_names_out())
        self.assertEqual(est.transform(["सिर्फमान्यता"]).nnz,0)
        self.assertNotIn("सिर्फमान्यता",est.get_feature_names_out())
        self.assertEqual(train.dtype,np.float32)

    def test_word_bigram(self):
        est=TextFeatures(ngram_range=(1,2),min_df=1,max_df=1.0,vocab_sample_size=0)
        est.fit(["भारत शिक्षा","हिंदी समाचार"])
        self.assertIn("भारत शिक्षा",est.get_feature_names_out())

    def test_bow_l2_and_nonnegative(self):
        est=TextFeatures(weighting="bow",ngram_range=(1,1),min_df=1,max_df=1.0,vocab_sample_size=0)
        x=est.fit_transform(["भारत भारत खेल","शिक्षा समाचार"])
        np.testing.assert_allclose(np.sqrt(x.multiply(x).sum(axis=1)).A1,1,rtol=1e-6)
        self.assertGreaterEqual(x.data.min(),0)

    def test_idf_uses_all_training_rows_not_discovery_subset(self):
        texts=["भारत शिक्षा"]*3+["भारत खेल"]*2+["भारत समाचार"]*5
        est=TextFeatures(ngram_range=(1,1),min_df=1,max_df=1.0,vocab_sample_size=3)
        est.fit(texts)
        vocab=est.vectorizer_.vocabulary_
        self.assertAlmostEqual(est.weighting_.idf_[vocab["भारत"]],1.0,places=6)
        self.assertEqual(est.discovery_rows_,3)

    def test_stopwords(self):
        est=make_features("word_tfidf_stopwords",SMALL,("और","भारत"))
        est.fit(["भारत और शिक्षा नहीं","खेल समाचार नहीं"])
        vocab=set(est.get_feature_names_out())
        self.assertNotIn("भारत",vocab); self.assertNotIn("और",vocab)
        self.assertIn("नहीं",vocab)

    def test_deterministic_stratified_discovery(self):
        y=np.repeat(np.arange(3),10)
        a=discovery_indices(len(y),y,9,42)
        b=discovery_indices(len(y),y,9,42)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(dict(Counter(y[a])),{0:3,1:3,2:3})

    def test_char_and_combined(self):
        texts=["किताबें शिक्षा भारत","खेल समाचार राष्ट्रीय","शिक्षा समाचार"]
        y=[0,1,0]
        est=make_features("combined_tfidf",SMALL)
        tr=est.fit_transform(texts,y)
        va=est.transform(["किताबें भारत"])
        self.assertEqual(tr.shape[1],va.shape[1])
        self.assertEqual(len(est.get_feature_names_out()),tr.shape[1])
        self.assertTrue(sparse.isspmatrix_csr(tr))
        np.testing.assert_allclose(np.sqrt(tr.multiply(tr).sum(axis=1)).A1,1,rtol=1e-6)

    def test_svd_prefix(self):
        x=sparse.csr_matrix(np.array([[1,2,0,0],[0,1,2,1],[1,0,0,1],[0,2,0,1]],dtype=np.float32))
        estimator=SVDPrefix(n_components=2,max_rank=3,n_iter=2).fit(x)
        y=estimator.transform(x)
        self.assertEqual(y.shape,(4,2)); self.assertEqual(y.dtype,np.float32)
        np.testing.assert_allclose(np.linalg.norm(y,axis=1),1,rtol=1e-6)

    def test_refit_pipeline_clone_and_cv(self):
        texts=["शिक्षा किताबें भारत", "शिक्षा स्कूल भारत","शिक्षा पाठ्यक्रम भारत","शिक्षा अध्ययन भारत",
               "खेल क्रिकेट भारत","खेल खिलाड़ी भारत","खेल मैदान भारत","खेल मैच भारत"]
        y=np.repeat([0,1],4)
        pipe=make_refit_pipeline("word_tfidf_unigram",SMALL,reduction={"kind":"chi2","dimensions":3},
                                 classifier=LinearSVC(dual="auto"))
        clone(pipe)
        scores=cross_val_score(pipe,texts,y,cv=StratifiedKFold(2,shuffle=True,random_state=42),scoring="f1_macro")
        self.assertEqual(len(scores),2)
        self.assertFalse(hasattr(pipe.named_steps["features"],"vectorizer_"))

    def test_matrix_statistics(self):
        x=sparse.csr_matrix([[0,0],[1,2]],dtype=np.float32)
        stat=matrix_stats(x)
        self.assertEqual(stat["zero_rows"],1); self.assertEqual(stat["nnz"],2)
        self.assertEqual(stat["density"],.5)

    def test_fingerprint_and_stopword_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root)
            verify_frozen(root);load_frozen_stopwords(root)
            (root/"results"/"metrics"/"phase3"/"effective_stopwords.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError,"stopword"):load_frozen_stopwords(root)
            (root/"dataset"/"processed"/"phase3"/"test.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError,"hash differs"):verify_frozen(root)

    def test_full_fixture_and_serialization(self):
        # Synthetic examples for software testing only, never experimental results.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); inputs=fixture(root)
            result=run_phase4(root,SMALL)
            self.assertEqual(result["status"],"READY_FOR_TRADITIONAL_ML")
            self.assertEqual(result["base_comparisons"],7)
            self.assertEqual(result["chi2_comparisons"],2)
            self.assertEqual(result["svd_comparisons"],2)
            self.assertEqual(len(result["all_experiments"]),11)
            self.assertTrue((root/"results"/"plots"/"phase4"/"01_feature_extraction_comparison.png").is_file())
            xtexts=pd.read_csv(root/"dataset"/"processed"/"phase3"/"val.csv").text.tolist()
            model=joblib.load(root/"models"/"phase4"/"best_sparse_pipeline.joblib")
            saved=sparse.load_npz(root/"features"/"phase4"/"X_val_sparse.npz")
            np.testing.assert_allclose(model.transform(xtexts).toarray(),saved.toarray(),atol=1e-6)
            dense=joblib.load(root/"models"/"phase4"/"best_dense_pipeline.joblib")
            saved_dense=np.load(root/"features"/"phase4"/"X_val_dense.npy",allow_pickle=False)
            np.testing.assert_allclose(dense.transform(xtexts),saved_dense,atol=1e-5)
            self.assertFalse((root/"features"/"phase4"/"X_test_sparse.npz").exists())
            self.assertEqual(len(np.load(root/"features"/"phase4"/"y_train.npy")),inputs["train"]["rows"])
            for part in inputs:
                self.assertEqual(file_hash(root/"dataset"/"processed"/"phase3"/f"{part}.csv"),inputs[part]["sha256"])

if __name__=="__main__": unittest.main()
