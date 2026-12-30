"""Additional UI-only regressions; uses the existing disposable Phase 10 fixtures."""
import tempfile
import unittest
from pathlib import Path
from test_phase10 import fixture
from src.phase10_inference import EXAMPLES

class PremiumUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            raise unittest.SkipTest("Streamlit UI testing is unavailable.")
        cls.AppTest=AppTest
        cls.tmp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.tmp.name);fixture(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def app(self):
        app=self.AppTest.from_file(str(self.root/"app_phase10.py"),default_timeout=30).run()
        self.assertFalse(app.exception)
        return app

    def click(self,app,label):
        return next(b for b in app.button if b.label==label).click().run()

    def test_examples_clear_and_draft(self):
        app=self.app()
        app.selectbox(key="sample_choice").set_value("khel").run()
        app=self.click(app,"Use example")
        self.assertEqual(app.text_area(key="news_input").value,EXAMPLES["khel"])
        app=self.click(app,"Classify article")
        self.assertTrue(any("Predicted category" in s.value for s in app.success))
        app.radio[0].set_value("Evaluation").run()
        app.radio[0].set_value("Classify news").run()
        self.assertEqual(app.text_area(key="news_input").value,EXAMPLES["khel"])
        self.assertTrue(any("Predicted category" in s.value for s in app.success))
        app=self.click(app,"Clear")
        self.assertEqual(app.text_area(key="news_input").value,"")
        self.assertFalse(any("Predicted category" in s.value for s in app.success))
        self.assertFalse(app.exception)

    def test_invalid_input_does_not_keep_stale_result(self):
        app=self.app()
        app.text_area(key="news_input").set_value(EXAMPLES["khel"])
        app=self.click(app,"Classify article")
        self.assertTrue(any("Predicted category" in s.value for s in app.success))
        app.text_area(key="news_input").set_value("English only")
        app=self.click(app,"Classify article")
        self.assertTrue(app.error)
        self.assertFalse(any("Predicted category" in s.value for s in app.success))
        self.assertFalse(app.exception)

    def test_model_comparison_toggle_and_explanation(self):
        app=self.app()
        app.text_area(key="news_input").set_value(EXAMPLES["khel"])
        app.checkbox[0].check()
        app.checkbox[1].uncheck()
        app=self.click(app,"Classify article")
        self.assertEqual(sum("Predicted category" in s.value for s in app.success),2)
        self.assertTrue(any(m.label=="Decision margin" for m in app.metric))
        self.assertTrue(any(m.label=="Model probability" for m in app.metric))
        self.assertFalse(any("Word-level explanation" in m.value for m in app.markdown))
        self.assertFalse(app.exception)

    def test_filter_and_deployment_navigation(self):
        app=self.app()
        app.radio[0].set_value("Evaluation").run()
        self.assertFalse(app.exception)
        app.multiselect[0].set_value([]).run()
        self.assertTrue(any("Select at least one experiment group" in i.value for i in app.info))
        app.multiselect[0].set_value(["traditional_ml"]).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Showing 1 of 2 candidates" in c.value for c in app.caption))
        app.radio[0].set_value("Deployment details").run()
        self.assertTrue(any("Frozen models verified" in s.value for s in app.success))
        self.assertFalse(app.exception)
