import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.preprocessing import clean_text, tokenize, sentence_lengths, remove_stopwords, script_statistics
from src.near_duplicates import shingle_hashes, jaccard, find_pairs, plan_retention
from src.data_validation import EXPECTED_LABELS, file_hash
from run_phase3 import run_phase3, check_snapshot
from src.eda import find_hindi_font, hindi_cloud
from collections import Counter
from PIL import features

class Phase3Tests(unittest.TestCase):
    def test_hindi_marks(self):
        self.assertEqual(clean_text("किताबें हिंदी शिक्षा"),"किताबें हिंदी शिक्षा")
        self.assertEqual(tokenize("COVID-19 में १२३"),["covid","19","में","१२३"])
    def test_html_url(self):
        self.assertEqual(clean_text("<p>भारत &amp; शिक्षा</p><script>alert(1)</script> https://example.com"),"भारत शिक्षा")
    def test_joiner_and_idempotence(self):
        self.assertEqual(clean_text("क्\u200dषेत्र"),"क्षेत्र")
        value=clean_text("हिंदी, NEWS! १२३")
        self.assertEqual(clean_text(value),value)
    def test_negations(self):
        self.assertEqual(remove_stopwords("यह नहीं है",{"यह","नहीं","है"}),"नहीं")
    def test_sentences(self):
        self.assertEqual(sentence_lengths("यह समाचार है। दूसरा वाक्य!"),[3,2])
    def test_scripts(self):
        h,l,n=script_statistics("भारत AI")
        self.assertGreater(h,0); self.assertEqual(l,2); self.assertEqual(n,h+l)
    def test_shingle_jaccard(self):
        a=shingle_hashes("एक दो तीन चार पाँच छह")
        self.assertEqual(jaccard(a,a),1)
        self.assertEqual(jaccard(a,shingle_hashes("एक दो")),0)
    def test_complete_prefix_search(self):
        rng=np.random.default_rng(42)
        base=np.arange(100,dtype=np.uint64)
        arrays=[base,np.arange(5,105,dtype=np.uint64),np.arange(20,120,dtype=np.uint64)]
        arrays.extend(np.unique(rng.integers(0,150,size=int(rng.integers(15,130)),dtype=np.uint64)) for _ in range(35))
        arrays.extend([np.empty(0,dtype=np.uint64),base.copy()])
        for threshold in (.5,.85,1):
            actual,_=find_pairs(arrays,threshold)
            wanted={(i,j) for i,a in enumerate(arrays) for j in range(i+1,len(arrays)) if jaccard(a,arrays[j])>=threshold}
            self.assertEqual({(i,j) for i,j,_ in actual},wanted)
    def test_group_priority_and_conflict(self):
        records=[
            {"text":"foo","labels":"a","partition":"train","article_id":"1"},
            {"text":"foo","labels":"a","partition":"test","article_id":"2"},
            {"text":"bar","labels":"b","partition":"val","article_id":"3"},
            {"text":"baz","labels":"a","partition":"train","article_id":"4"},
            {"text":"","labels":"a","partition":"train","article_id":"5"}]
        decisions,_=plan_retention(records,[(2,3,.9)])
        self.assertEqual(decisions[0],("remove_duplicate_component",1))
        self.assertEqual(decisions[1],("keep",1))
        self.assertEqual(decisions[2][0],"quarantine_conflicting_component")
        self.assertEqual(decisions[3][0],"quarantine_conflicting_component")
        self.assertEqual(decisions[4][0],"quarantine_empty")
    def test_hindi_cloud(self):
        font=find_hindi_font()
        if not font or not features.check_feature("raqm"): self.skipTest("No Hindi font/RAQM")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"cloud.png"
            self.assertGreater(hindi_cloud(Counter({"भारत":12,"शिक्षा":5,"खेल":4}),path,font),0)
            self.assertGreater(path.stat().st_size,0)
    def test_pipeline_fixture(self):
        # Synthetic, tiny records for mechanics only; not real news or research results.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/"dataset"; meta=data/"metadata"; meta.mkdir(parents=True)
            paths={}
            frames={}
            for n,p in enumerate(("train","val","test")):
                rows=[{"text":f"शिक्षा समाचार {n*20+i} परिचय {p} {label}","labels":label} for i,label in enumerate(sorted(EXPECTED_LABELS))]
                frames[p]=pd.DataFrame(rows)
            # Create one cross-split exact match that should retain only the test copy.
            extra=frames["test"].iloc[[0]].copy(); extra["text"]=extra["text"]+"!"
            frames["train"]=pd.concat([frames["train"],extra],ignore_index=True)
            frames["raw"]=pd.concat(list(frames.values()),ignore_index=True)
            for p,df in frames.items():
                path=data/f"{p}.csv";df.to_csv(path,index=False)
                paths[p]={"rows":len(df),"sha256":file_hash(path),"class_distribution":df.labels.value_counts().to_dict()}
            (meta/"phase2_validation_report.json").write_text(json.dumps({"status":"PASS","warnings":[],"datasets":paths}))
            before={p:file_hash(data/f"{p}.csv") for p in frames}
            result=run_phase3(root,threshold=.85,stopwords_bundle=(frozenset({"का"}),{"source":"synthetic fixture only"}))
            self.assertEqual(result["retained_total"],33)
            self.assertEqual(result["row_decisions"]["remove_duplicate_component"],1)
            self.assertEqual(result["retained_near_duplicate_pairs"],0)
            self.assertEqual(before,{p:file_hash(data/f"{p}.csv") for p in frames})
            self.assertTrue((meta/"phase3_summary.json").is_file())
            self.assertTrue((root/"results"/"plots"/"phase3"/"01_class_distribution.png").is_file())
            (data/"train.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError,"changed"):
                check_snapshot(root)

if __name__=="__main__": unittest.main()
