"""Scikit-learn-compatible, Hindi-safe, train-fitted feature pipelines.

All vocabulary discovery and corpus statistics are fit on the input training
fold. Phase 4 inputs are already normalized by src.preprocessing.clean_text.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import normalize, Normalizer
from sklearn.utils.validation import check_is_fitted

SEED = 42
DEFAULT_CONFIG = {
    "seed": SEED, "word_max_features": 30000, "char_max_features": 40000,
    "vocab_sample_size": 8000, "min_df": 2, "max_df": 0.98,
    "chi2_dims": [5000, 10000], "svd_dims": [64, 128, 256],
    "svd_n_iter": 3, "probe_c": 1.0, "probe_max_iter": 5000,
    "threads": 4,
}
BASE_IDS = (
    "bow_unigram", "bow_unigram_bigram", "word_tfidf_unigram",
    "word_tfidf_unigram_bigram", "char_tfidf_3_5",
    "combined_tfidf", "word_tfidf_stopwords",
)
WORD_COMPONENT = "word_tfidf_unigram_bigram"
CHAR_COMPONENT = "char_tfidf_3_5"


def discovery_indices(n, y=None, sample_size=8000, seed=SEED):
    """Deterministic, preferably stratified discovery subset; never external rows."""
    if sample_size <= 0 or sample_size >= n:
        return np.arange(n)
    if y is not None:
        try:
            idx, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=sample_size,
                                                  random_state=seed).split(np.zeros(n), y))
            return np.sort(idx)
        except ValueError:
            pass  # tiny folds can make stratification impossible
    return np.sort(np.random.default_rng(seed).choice(n, sample_size, replace=False))


def as_csr32(x):
    return x.tocsr().astype(np.float32, copy=False)


class TextFeatures(BaseEstimator, TransformerMixin):
    """Bounded train-only vocabulary discovery; full training weighting.

    BoW uses L2-normalized counts. TF-IDF uses smoothed IDF and log-scaled TF.
    Word tokenization uses whitespace to retain Devanagari combining marks.
    """
    def __init__(self, weighting="tfidf", analyzer="word", ngram_range=(1, 2),
                 max_features=30000, vocab_sample_size=8000, min_df=2,
                 max_df=0.98, stop_words=None, seed=SEED):
        self.weighting = weighting
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.vocab_sample_size = vocab_sample_size
        self.min_df = min_df
        self.max_df = max_df
        self.stop_words = stop_words
        self.seed = seed

    def _count(self, vocabulary=None):
        args = dict(analyzer=self.analyzer, ngram_range=self.ngram_range,
                    lowercase=False, dtype=np.float32)
        if self.analyzer == "word":
            args.update(tokenizer=str.split, token_pattern=None,
                        stop_words=list(self.stop_words) if self.stop_words else None)
        if vocabulary is None:
            args.update(max_features=self.max_features, min_df=self.min_df, max_df=self.max_df)
        else:
            args["vocabulary"] = vocabulary
        return CountVectorizer(**args)

    def fit_counts(self, X, y=None):
        texts = list(X)
        idx = discovery_indices(len(texts), y, self.vocab_sample_size, self.seed)
        self.discovery_rows_ = len(idx)
        discovery = self._count()
        discovery.fit([texts[i] for i in idx])
        vocabulary = discovery.vocabulary_
        del discovery
        self.vectorizer_ = self._count(vocabulary=vocabulary)
        raw = as_csr32(self.vectorizer_.fit_transform(texts))
        return raw

    def fit_weighting(self, raw):
        if self.weighting == "tfidf":
            self.weighting_ = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True,
                                             sublinear_tf=True).fit(raw)
        elif self.weighting == "bow":
            self.weighting_ = None
        else:
            raise ValueError(f"Unknown weighting: {self.weighting}")
        self.n_features_out_ = raw.shape[1]
        return self

    def weight_counts(self, raw):
        if self.weighting_ is None:
            return as_csr32(normalize(raw, norm="l2", copy=True))
        return as_csr32(self.weighting_.transform(raw, copy=True))

    def fit_transform(self, X, y=None, **fit_params):
        raw = self.fit_counts(X, y)
        self.fit_weighting(raw)
        return self.weight_counts(raw)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        check_is_fitted(self, ["vectorizer_", "weighting_", "n_features_out_"])
        return self.weight_counts(as_csr32(self.vectorizer_.transform(X)))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "vectorizer_")
        return self.vectorizer_.get_feature_names_out()


def combine_features(word, char):
    """Equal L2-norm contribution per nonempty feature block."""
    result = sparse.hstack((word, char), format="csr", dtype=np.float32)
    return as_csr32(normalize(result, norm="l2", copy=False))


class CombinedFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, word, char):
        self.word = word
        self.char = char

    def fit_transform(self, X, y=None, **fit_params):
        texts = list(X)
        self.word_ = clone(self.word)
        self.char_ = clone(self.char)
        a = self.word_.fit_transform(texts, y)
        b = self.char_.fit_transform(texts, y)
        self.n_features_out_ = a.shape[1] + b.shape[1]
        return combine_features(a, b)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        check_is_fitted(self, ["word_", "char_"])
        texts = list(X)
        return combine_features(self.word_.transform(texts), self.char_.transform(texts))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, ["word_", "char_"])
        return np.concatenate((np.char.add("word:", self.word_.get_feature_names_out().astype(str)),
                               np.char.add("char:", self.char_.get_feature_names_out().astype(str))))


class SVDPrefix(BaseEstimator, TransformerMixin):
    """One training-fitted randomized SVD, then a fixed component prefix.

    Prefixes are row-normalized. Fit can be repeated independently inside CV.
    All candidates in Phase 4 share the same largest-rank decomposition.
    """
    def __init__(self, n_components=128, max_rank=256, n_iter=3, seed=SEED):
        self.n_components = n_components
        self.max_rank = max_rank
        self.n_iter = n_iter
        self.seed = seed

    def fit(self, X, y=None):
        rank = min(self.max_rank, X.shape[0] - 1, X.shape[1] - 1)
        if rank < 1:
            raise ValueError("Insufficient rows/features for Truncated SVD")
        self.svd_ = TruncatedSVD(n_components=rank, algorithm="randomized",
                                 n_iter=self.n_iter, random_state=self.seed).fit(X)
        self.actual_components_ = min(self.n_components, self.svd_.components_.shape[0])
        return self

    def transform(self, X):
        check_is_fitted(self, ["svd_", "actual_components_"])
        return normalized_prefix(self.svd_.transform(X), self.actual_components_)


def normalized_prefix(transformed, n_components):
    # Copy because different prefixes must be independently normalized.
    prefix = np.array(transformed[:, :n_components], dtype=np.float32, order="C", copy=True)
    return normalize(prefix, norm="l2", copy=False)


def make_features(feature_id, config=None, stopwords=()):
    """Fresh, unfitted estimator factory for later fold-safe CV."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    shared = dict(vocab_sample_size=cfg["vocab_sample_size"], min_df=cfg["min_df"],
                  max_df=cfg["max_df"], seed=cfg["seed"])
    if feature_id == "combined_tfidf":
        return CombinedFeatures(make_features(WORD_COMPONENT, cfg, stopwords),
                                make_features(CHAR_COMPONENT, cfg, stopwords))
    if feature_id == CHAR_COMPONENT:
        return TextFeatures(weighting="tfidf", analyzer="char_wb", ngram_range=(3, 5),
                            max_features=cfg["char_max_features"], **shared)
    if feature_id not in BASE_IDS:
        raise ValueError(f"Unknown representation: {feature_id}")
    if feature_id == "word_tfidf_stopwords" and not stopwords:
        raise ValueError("Frozen Hindi stopword list required")
    weighting = "bow" if feature_id.startswith("bow_") else "tfidf"
    ngrams = (1, 1) if feature_id.endswith("_unigram") else (1, 2)
    return TextFeatures(weighting=weighting, analyzer="word", ngram_range=ngrams,
                        max_features=cfg["word_max_features"],
                        stop_words=tuple(sorted(stopwords)) if feature_id=="word_tfidf_stopwords" else None,
                        **shared)


def make_refit_pipeline(feature_id, config, stopwords=(), reduction=None, classifier=None):
    """Use this in GridSearchCV/RandomizedSearchCV, NOT the frozen Phase 4 matrices.

    Every estimator (including the vocabulary, IDF, chi2 and SVD) is fresh and
    will be trained using only the current fold.
    """
    steps = [("features", make_features(feature_id, config, stopwords))]
    if reduction:
        if reduction["kind"] == "chi2":
            steps.append(("reduce", SelectKBest(chi2, k=int(reduction["dimensions"]))))
            steps.append(("renormalize", Normalizer(norm="l2")))
        elif reduction["kind"] == "svd":
            steps.append(("reduce", SVDPrefix(n_components=int(reduction["dimensions"]),
                         max_rank=int(reduction["max_rank"]), n_iter=config["svd_n_iter"],
                         seed=config["seed"])))
        else:
            raise ValueError(f"Unknown reduction: {reduction}")
    if classifier is not None:
        steps.append(("classifier", classifier))
    return Pipeline(steps)
