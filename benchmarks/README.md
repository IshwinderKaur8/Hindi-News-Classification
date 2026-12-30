# Experimental benchmark

Measured on the same held-out test set; primary models selected using validation data.

| Model | Test accuracy | Test Macro-F1 | Weighted F1 |
|---|---:|---:|---:|
| Linear SVM | 92.41% | 92.53% | 92.38% |
| DNN · l2 1e-4 | 90.83% | 90.84% | 90.78% |

See [the complete 25-model comparison](model_comparison.csv) and [experiment configuration summary](summary.json). Training times have distinct bases (ML classifier fit; DNN parameter-update loop) and exclude feature fitting.
