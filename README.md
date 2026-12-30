# Hindi News Classification

**End-to-end Indic-language NLP experimentation | Sparse ML vs. a NumPy neural network**

A reproducible research-style Hindi news classification system built around a controlled comparison of traditional machine learning and a fully connected deep neural network implemented from first principles. The project includes a local Streamlit inference interface, Unicode-aware preprocessing, leakage-aware evaluation, and tested optimization algorithms.

## Results at a glance

| Validation-selected primary model | Test accuracy | Test Macro-F1 |
|---|---:|---:|
| Linear SVM | 92.41% | **92.53%** |
| Scratch DNN | 90.83% | 90.84% |

33,209 retained articles · 11 categories · 25 frozen candidate evaluations · 4,982 independent test articles.

**Key finding:** sparse TF-IDF + Linear SVM outperformed the tuned dense DNN on Macro-F1 in this experiment. This illustrates the importance of strong baselines and representation choice rather than assuming a deeper model is better.

![Independent test Macro-F1 comparison](benchmarks/test_macro_f1.png)

[Full benchmark](benchmarks/README.md) | [Results notebook](notebooks/00_benchmark_overview.ipynb) | [Scratch network](src/dnn.py) | [Optimizers](src/optimizer_algorithms.py)

## Pipeline

```mermaid
flowchart LR
    A[Hindi news corpus] --> B[Validation and deduplication]
    B --> C[Train / validation / test]
    C --> D[Word and character features]
    D --> E[Sparse ML]
    D --> F[SVD + NumPy DNN]
    E --> G[Validation selection]
    F --> G
    G --> H[Frozen test evaluation]
    H --> I[Local Streamlit inference]
```

- Unicode NFC normalization and Devanagari-aware tokenization; exact and word-trigram duplicate detection.
- Train-only BoW, word/character TF-IDF, chi-square feature selection and Truncated SVD.
- Six traditional classifiers with fold-local feature fitting and cross-validation.
- Scratch forward/backward propagation, stable softmax, cross-entropy and numerical gradient checks.
- Controlled comparison of six optimizer variants and L1, L2, inverted dropout and early stopping.
- Observed misclassification patterns, class-balanced source-label verification and limitations.

## Repository map

| Path | Purpose |
|---|---|
| `src/` | Core preprocessing, features, models, optimization and inference |
| `notebooks/` | Visible implementation code and safe aggregate benchmark |
| `tests/` | Synthetic-fixture automated tests |
| `benchmarks/` | Releasable aggregate experimental results |
| `docs/reproduction.md` | Data access, experiment order and local deployment |
| `run_phase2.py` … `run_phase10.py` | Original staged experiment entrypoints |

## Quick start (no dataset required for focused tests)

Python 3.10+; use an isolated environment. Exact recorded scientific versions are documented in [benchmark metadata](benchmarks/summary.json); the dependency ranges are portable rather than an exact environment lock.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import sys, unittest; sys.path.insert(0, 'tests'); suite = unittest.defaultTestLoader.loadTestsFromNames(['test_phase6.ScratchTests', 'test_phase7.OptimizerTests', 'test_phase8.RegularizationTests']); sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())"
```

To train the corpus-dependent pipeline and start the app, see [reproduction notes](docs/reproduction.md). This repository intentionally does not distribute the corpus or trained artifacts, so launching the classifier directly from a fresh clone is not supported until the required local artifacts are generated.

## Data and responsible evaluation

Source: [L3Cube-IndicNews Hindi LDC](https://github.com/l3cube-pune/indic-nlp) ([paper](https://aclanthology.org/2023.icon-1.37/)). The original project used a new stratified split, not the published benchmark partitions. Course-use permission does not imply permission for public redistribution. Raw and processed articles, manual annotation records, fitted models, feature matrices, and original article-level error outputs are deliberately withheld. The public notebooks have cleared outputs to avoid exposing corpus data; the aggregate benchmark is provided separately.

The manual audit was a single-reviewer verification of existing source categories, not independent relabeling. No inter-annotator agreement is claimed. Results are conditional on the recorded split and model configuration; publisher/time-disjoint generalization is not established.

## Acknowledgments

L3Cube-Pune for the IndicNews research dataset. The original experiment was developed as an academic project. Third-party dependencies and included fonts retain their own licenses; no dataset or model redistribution license is granted by this repository.
