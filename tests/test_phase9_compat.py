"""Regression coverage for empty and nonempty Arrow-backed error tables."""
import unittest
import numpy as np
import pandas as pd
from src.phase9_compat import error_tables

class ArrowRegressionTests(unittest.TestCase):
    def fixture(self, wrong=False, storage="python"):
        labels=pd.Series(["a","a","b"],dtype=pd.StringDtype(storage=storage))
        predicted=labels.copy()
        if wrong: predicted.iloc[1]="b"
        return pd.DataFrame({
            "actual_label":labels,"predicted_label":predicted,
            "correct":np.array([True,not wrong,True]),
            "word_count":[5,15,45],"score_kind":["predict_proba"]*3,
            "predicted_class_score":[.9,.45,.95],"top_two_score_gap":[.8,.1,.9],
            "contains_latin":[False,True,False],"zero_feature_row":[False]*3,
            "test_row_index":[0,1,2]})
    def check_storage(self, storage):
        _,pairs,bins,_,sample=error_tables(self.fixture(storage=storage))
        self.assertTrue(pairs.empty)
        self.assertEqual(len(sample),0)
        self.assertTrue(pd.api.types.is_integer_dtype(pairs.true_class_support))
        self.assertTrue(pd.api.types.is_float_dtype(pairs.fraction_of_true_class))
        self.assertEqual(bins.support.sum(),3)
        self.assertTrue(np.isnan(bins.error_rate.iloc[-1]))
        _,pairs,bins,_,sample=error_tables(self.fixture(wrong=True,storage=storage))
        self.assertEqual(pairs.true_class_support.tolist(),[2])
        self.assertEqual(pairs.fraction_of_true_class.tolist(),[.5])
        self.assertEqual(len(sample),1)
    def test_python_string(self):
        self.check_storage("python")
    def test_arrow_string(self):
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("PyArrow unavailable")
        self.check_storage("pyarrow")
