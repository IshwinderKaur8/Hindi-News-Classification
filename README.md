# Hindi News Classification

[![CI](https://github.com/IshwinderKaur8/Hindi-News-Classification/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/IshwinderKaur8/Hindi-News-Classification/actions/workflows/ci.yml)

[**Interactive Project Showcase**](https://ishwinderkaur8.github.io/Hindi-News-Classification/)

[**Interactive Benchmark Dashboard**](https://ishwinderkaur8.github.io/Hindi-News-Classification/benchmarks.html)

**An end-to-end Hindi NLP system comparing sparse machine learning with a neural network built from scratch in NumPy.**

A research-oriented classification pipeline for 11 Hindi news categories, covering dataset auditing, Unicode-aware preprocessing, feature engineering, controlled model selection, optimization experiments, held-out evaluation, and a local Streamlit inference application.

[Experimental results](benchmarks/README.md) · [Benchmark notebook](notebooks/00_benchmark_overview.ipynb) · [Neural network source](src/dnn.py) · [Optimization algorithms](src/optimizer_algorithms.py) · [Reproduction guide](docs/reproduction.md)

<!-- project-video:start -->
## Project demonstration

[![Watch the 1 minute 56 second Hindi News Classification project walkthrough](docs/media/project-demo-poster.png)](https://ishwinderkaur8.github.io/Hindi-News-Classification/#walkthrough)

[Watch the video with chapters](https://ishwinderkaur8.github.io/Hindi-News-Classification/#walkthrough) · [Download the captioned MP4](https://ishwinderkaur8.github.io/Hindi-News-Classification/media/project-demo.mp4)

Actual local model inference, word-level explainability, frozen model evaluation and the public benchmark dashboard. The video contains embedded English captions and no audio.

<!-- project-video:end -->

<!-- technical-report:start -->
## Technical case study

[Read the technical report (PDF, 8 pages)](https://ishwinderkaur8.github.io/Hindi-News-Classification/technical-report.pdf) · [View PDF in repository](docs/technical-report.pdf)

A concise engineering case study covering corpus integrity, feature selection, classical ML, scratch NumPy neural networks, optimization, held-out evaluation and the limitations of the study. Includes the complete comparison of all 25 frozen candidates.

<!-- technical-report:end -->

## Results at a glance

| Retained articles | News categories | Frozen candidate evaluations | Held-out test articles |
|:---:|:---:|:---:|:---:|
| 33,209 | 11 | 25 | 4,982 |

| Validation-selected model | Test accuracy | Test Macro-F1 |
|---|---:|---:|
| Word TF-IDF + Linear SVM | **92.41%** | **92.53%** |
| Scratch NumPy DNN | 90.83% | 90.84% |

![Held-out test Macro-F1 comparison for Linear SVM and the scratch DNN](benchmarks/test_macro_f1.png)

**Key finding:** the sparse Linear SVM achieved approximately 1.70 percentage points higher test Macro-F1 than the tuned dense DNN. On this representation and split, additional neural-network complexity did not outperform the strong classical baseline. Macro-F1 gives equal weight to each news category, including minority classes.

Explore the [complete model comparison](benchmarks/model_comparison.csv), [benchmark analysis](benchmarks/README.md), and [recorded experiment configuration](benchmarks/summary.json).

## Application Preview

An interactive Streamlit application for Hindi news classification,
model comparison, prediction analysis and reproducible inference.

### Interactive News Classification

Classify Hindi headlines and articles across 11 news categories
using the validation-selected Linear SVM or scratch NumPy DNN.

![Linear SVM Classification](docs/screenshots/05_linear_svm_example_classification.png)

### Experimental Evaluation

Explore the recorded performance of 25 frozen model candidates,
compare evaluation metrics and investigate per-category performance.

![Model Evaluation](docs/screenshots/02_model_evaluation.png)

### Explainable Predictions

Inspect the DNN's category-wise probability distribution and
word-level perturbation explanations.

![DNN Prediction Analysis](docs/screenshots/07_dnn_model_example_prediction_analysis.png)

<details>
<summary><strong>View additional application screenshots</strong></summary>

### Application Overview

![Application Overview](docs/screenshots/01_application_overview.png)

### Per-Category Evaluation

![Confusion Matrix](docs/screenshots/03_per-category_evaluation.png)

### DNN Model Classification

![DNN Classification](docs/screenshots/06_dnn_model_example_classification.png)

### Deployment and Reproducibility

![Deployment Details](docs/screenshots/04_deployment_details.png)

</details>

> Screenshots were captured from the locally deployed application
> using the verified fitted models and original demonstration inputs.
> The public repository does not redistribute restricted model artifacts.

## Engineering and research highlights

| Area | Implementation |
|---|---|
| Data quality | Unicode NFC normalization, Devanagari-aware tokenization, exact and word-trigram duplicate detection, and source-label verification |
| Feature engineering | Train-only BoW and word/character TF-IDF, chi-square feature selection, Truncated SVD |
| Classical ML | Six classifiers, fold-local feature fitting, cross-validation and hyperparameter selection |
| Deep learning | NumPy forward/backward propagation, numerically stable softmax, cross-entropy, and numerical gradient checks |
| Optimization | Controlled comparison of six optimizer variants; L1, L2, inverted dropout, and early stopping experiments |
| Evaluation | Validation-based selection, frozen held-out evaluation, per-class metrics and error analysis |
| Application | Local Streamlit inference UI using the fitted pipeline, with artifact-integrity checks |

## System architecture

```mermaid
flowchart TD
    A[Hindi news corpus] --> B[Validation and annotation audit]
    B --> C[Normalization and duplicate review]
    C --> D[Train / validation / test partitions]
    D --> E[Train-only text features]
    E --> F[Sparse ML classifiers]
    E --> G[Truncated SVD]
    G --> H[Scratch NumPy DNN]
    F --> I[Validation-based model selection]
    H --> I
    I --> J[Frozen held-out test evaluation]
    I --> K[Local inference application]
    J --> L[Aggregate benchmark and error analysis]
```

### Neural network from first principles

The selected DNN configuration uses 256 SVD features, a 64-unit sigmoid hidden layer and an 11-class softmax output. The model was selected using validation Macro-F1 after controlled architecture, optimizer and regularization experiments.

| Selected configuration | Value |
|---|---|
| Trainable parameters | 17,163 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Batch size | 16 |
| L2 regularization | 0.0001 |
| Best epoch | 94 |
| Validation Macro-F1 | 91.62% |

See the [scratch network](src/dnn.py) and [optimization algorithms](src/optimizer_algorithms.py) for the actual implementation.

## Repository structure

| Path | Contents |
|---|---|
| `src/` | Preprocessing, features, classifiers, DNN, optimization, evaluation and inference |
| `notebooks/` | Implementation notebooks and public aggregate benchmark notebook |
| `tests/` | Automated tests, including synthetic-fixture tests |
| `benchmarks/` | Shareable aggregate metrics, comparison chart and experiment metadata |
| `docs/reproduction.md` | Data access, experimental execution order and local deployment |
| `run_phase2.py` … `run_phase10.py` | Staged experiment entrypoints |

## Quick start — dataset-free verification

The focused tests below run on synthetic fixtures without the original news corpus. Use Python 3.10+ in an isolated environment. The recorded scientific library versions are listed in [benchmark metadata](benchmarks/summary.json); the requirements file contains portable dependency ranges rather than an exact lockfile.

```powershell
git clone https://github.com/IshwinderKaur8/Hindi-News-Classification.git
cd Hindi-News-Classification
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import sys, unittest; sys.path.insert(0, 'tests'); suite = unittest.defaultTestLoader.loadTestsFromNames(['test_phase6.ScratchTests', 'test_phase7.OptimizerTests', 'test_phase8.RegularizationTests']); sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())"
```

### Local inference and full experiments

This public repository intentionally excludes the original corpus and fitted artifacts. The classifier is therefore **not ready to launch from a fresh public clone**. After authorized data access, training and deployment preflight, the existing local interface can be launched with `python run_phase10.py`. Follow the [reproduction guide](docs/reproduction.md) for the complete workflow.

## Dataset, reproducibility and limitations

- **Source:** [L3Cube-IndicNews Hindi LDC](https://github.com/l3cube-pune/indic-nlp) ([research paper](https://aclanthology.org/2023.icon-1.37/)). The experiment used a new stratified split rather than the published benchmark partitions.
- **Evaluation discipline:** preprocessing and learned features are fitted on training data (or the training fold in cross-validation). Final model selection is based on validation results; the table reports the recorded held-out test results.
- **Annotation:** a single-reviewer manual verification of 330 source-labeled articles was performed. No independent second annotator or inter-annotator agreement is claimed.
- **Limitations:** the results are specific to the recorded split and configuration. Publisher-disjoint or time-disjoint generalization has not been established.
- **Public release:** raw and processed articles, manual annotation records, fitted models, feature matrices, and article-level error outputs are not redistributed here. Public notebooks have cleared outputs to avoid exposing corpus data; aggregate results are supplied separately. Academic-use permission does not establish public redistribution rights.

## Acknowledgments

L3Cube-Pune for the IndicNews research dataset. This work originated as an academic data science project. Third-party dependencies and included fonts retain their respective licenses. No dataset or fitted-artifact redistribution license is granted by this repository.
