"""Traditional ML estimators and bounded, reproducible hyperparameter grids."""
from __future__ import annotations
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import ParameterGrid

MODEL_IDS=("knn","decision_tree","random_forest","naive_bayes","logistic_regression","linear_svm")
MODEL_NAMES={
    "knn":"K-Nearest Neighbors","decision_tree":"Decision Tree","random_forest":"Random Forest",
    "naive_bayes":"Multinomial Naive Bayes","logistic_regression":"Logistic Regression","linear_svm":"Linear SVM",
}

def make_estimator(model_id, seed=42, threads=4, max_iter=1500):
    if model_id=="knn":
        return KNeighborsClassifier(algorithm="brute",metric="cosine",n_jobs=1)
    if model_id=="decision_tree":
        return DecisionTreeClassifier(random_state=seed)
    if model_id=="random_forest":
        return RandomForestClassifier(random_state=seed,n_jobs=threads)
    if model_id=="naive_bayes":
        return MultinomialNB()
    if model_id=="logistic_regression":
        return LogisticRegression(C=1.0,solver="lbfgs",max_iter=max_iter,random_state=seed)
    if model_id=="linear_svm":
        return LinearSVC(dual="auto",max_iter=max(10000,max_iter),random_state=seed)
    raise ValueError(f"Unknown classifier: {model_id}")


def search_grids(profile="standard"):
    # List-of-dicts grids permit a small systematic set of feasible combinations.
    if profile not in {"standard","compact"}:
        raise ValueError("profile must be standard or compact")
    standard={
        "knn":[{"n_neighbors":[3,7,15],"weights":["uniform"]},
               {"n_neighbors":[7],"weights":["distance"]}],
        "decision_tree":[{"criterion":["gini"],"max_depth":[30,60],"min_samples_leaf":[2]},
                         {"criterion":["entropy"],"max_depth":[60],"min_samples_leaf":[2,5]}],
        "random_forest":[{"n_estimators":[80,160],"max_depth":[60],"max_features":["sqrt"],
                          "min_samples_leaf":[1],"class_weight":[None]},
                         {"n_estimators":[120],"max_depth":[None],"max_features":["sqrt"],
                          "min_samples_leaf":[1],"class_weight":["balanced_subsample"]},
                         {"n_estimators":[120],"max_depth":[60],"max_features":[0.02],
                          "min_samples_leaf":[1],"class_weight":[None]}],
        "naive_bayes":{"alpha":[0.01,0.1,0.5,1.0]},
        "logistic_regression":{"C":[0.5,2.0,8.0],"class_weight":[None,"balanced"]},
        "linear_svm":{"C":[0.1,1.0,4.0],"class_weight":[None,"balanced"]},
    }
    if profile=="standard":
        return standard
    return {
        "knn":[{"n_neighbors":[5,11],"weights":["uniform"]},
               {"n_neighbors":[5],"weights":["distance"]}],
        "decision_tree":{"criterion":["gini"],"max_depth":[30,60],"min_samples_leaf":[2]},
        "random_forest":{"n_estimators":[60,100],"max_depth":[60],"max_features":["sqrt"],
                         "min_samples_leaf":[1]},
        "naive_bayes":{"alpha":[0.1,1.0]},
        "logistic_regression":{"C":[1.0,4.0],"class_weight":[None]},
        "linear_svm":{"C":[0.5,2.0],"class_weight":[None]},
    }


def candidate_count(grids):
    return sum(len(ParameterGrid(grids[m])) for m in MODEL_IDS)
