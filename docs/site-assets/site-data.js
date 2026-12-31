/* Public aggregate metrics from the recorded Phase 9 evaluation. */
window.HINDI_NEWS_DATA = Object.freeze({
  "models": [
    {
      "name": "Linear SVM",
      "family": "traditional_ml",
      "testAccuracy": 0.9241268566840626,
      "testMacroF1": 0.9253340812347223,
      "validationMacroF1": 0.9303677819453249,
      "testMacroAUC": 0.9937279561156548
    },
    {
      "name": "Scratch NumPy DNN",
      "family": "scratch_dnn",
      "testAccuracy": 0.9082697711762344,
      "testMacroF1": 0.908374597976474,
      "validationMacroF1": 0.9161522661583114,
      "testMacroAUC": 0.9944117779128302
    }
  ],
  "testRows": 4982,
  "total": 33209,
  "candidates": 25
});
