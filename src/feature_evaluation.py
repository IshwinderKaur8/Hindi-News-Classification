"""Validation-only comparison metrics and plots."""
import time
import warnings
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.svm import LinearSVC
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def matrix_stats(x):
    if sparse.issparse(x):
        x = x.tocsr()
        nbytes = x.data.nbytes+x.indices.nbytes+x.indptr.nbytes
        zeros = int(np.count_nonzero(np.diff(x.indptr)==0))
        nnz = int(x.nnz)
        if not np.isfinite(x.data).all():
            raise ValueError("Nonfinite sparse features")
    else:
        nbytes = x.nbytes
        zeros = int(np.count_nonzero(~np.any(x,axis=1)))
        nnz = int(np.count_nonzero(x))
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite dense features")
    return {"rows":int(x.shape[0]),"dimensions":int(x.shape[1]),"nnz":nnz,
            "density":nnz/(x.shape[0]*x.shape[1]),
            "memory_mib":nbytes/(1024*1024),"zero_rows":zeros,"dtype":str(x.dtype)}


def evaluate_probe(name, kind, base_id, train, val, y_train, y_val, config,
                   fit_seconds, transform_seconds):
    if train.shape[0]!=len(y_train) or val.shape[0]!=len(y_val) or train.shape[1]!=val.shape[1]:
        raise ValueError("Feature/label alignment failure")
    tr,va=matrix_stats(train),matrix_stats(val)
    model=LinearSVC(C=config["probe_c"],dual="auto",max_iter=config["probe_max_iter"],
                    random_state=config["seed"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start=time.perf_counter(); model.fit(train,y_train); fit_time=time.perf_counter()-start
    start=time.perf_counter(); pred=model.predict(val); predict_time=time.perf_counter()-start
    converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
    return {
        "representation":name,"kind":kind,"base_id":base_id,"dimensions":tr["dimensions"],
        "validation_accuracy":float(accuracy_score(y_val,pred)),
        "validation_macro_precision":float(precision_score(y_val,pred,average="macro",zero_division=0)),
        "validation_macro_recall":float(recall_score(y_val,pred,average="macro",zero_division=0)),
        "validation_macro_f1":float(f1_score(y_val,pred,average="macro",zero_division=0)),
        "validation_weighted_f1":float(f1_score(y_val,pred,average="weighted",zero_division=0)),
        "feature_fit_seconds":float(fit_seconds),"validation_transform_seconds":float(transform_seconds),
        "probe_fit_seconds":float(fit_time),"validation_inference_seconds":float(predict_time),
        "train_nnz":tr["nnz"],"train_density":tr["density"],"train_memory_mib":tr["memory_mib"],
        "validation_memory_mib":va["memory_mib"],"train_zero_rows":tr["zero_rows"],
        "validation_zero_rows":va["zero_rows"],"dtype":tr["dtype"],
        "probe_converged":converged,
    }


def rank_key(row):
    return (-row["validation_macro_f1"],row["dimensions"],row["representation"])


def generate_plots(df, svd_variance, plots):
    plots=Path(plots); plots.mkdir(parents=True,exist_ok=True)
    sns.set_theme(style="whitegrid")
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(plots/name,dpi=160,bbox_inches="tight",facecolor="white")
        plt.close(fig)
    base=df[df.kind=="base"].sort_values("validation_macro_f1")
    fig,ax=plt.subplots(figsize=(11,6))
    ax.barh(base.representation,base.validation_macro_f1,color="#427e9f")
    ax.set(xlabel="Validation Macro F1",title="Feature representation comparison (fixed LinearSVC)",xlim=(0,1))
    for y,value in enumerate(base.validation_macro_f1):ax.text(min(value+.012,.97),y,f"{value:.4f}",va="center",fontsize=9)
    save(fig,"01_feature_extraction_comparison.png")
    reduced=df[df.kind!="base"]
    winner_id=reduced.iloc[0].base_id
    subset=df[(df.representation==winner_id)|(df.kind!="base")].sort_values("dimensions")
    fig,ax=plt.subplots(figsize=(11,6))
    ax.barh(subset.representation,subset.validation_macro_f1,color=["#427e9f" if k=="base" else "#39a084" if k=="chi2" else "#ae7740" for k in subset.kind])
    ax.set(xlabel="Validation Macro F1",title="Selected base vs. Chi-square and Truncated SVD",xlim=(0,1))
    save(fig,"02_dimensionality_reduction_comparison.png")
    fig,ax=plt.subplots(figsize=(11,6))
    ordered=df.sort_values("train_memory_mib")
    ax.barh(ordered.representation,ordered.train_memory_mib,color="#577b91")
    ax.set(xlabel="Training matrix memory (MiB)",title="Memory footprint (CSR or dense matrix)")
    save(fig,"03_feature_memory.png")
    fig,ax=plt.subplots(figsize=(9,5))
    ax.plot(np.arange(1,len(svd_variance)+1),np.cumsum(svd_variance),color="#397b8c",lw=2)
    ax.set(xlabel="SVD components",ylabel="Cumulative explained variance ratio",title="Training-fitted Truncated SVD")
    save(fig,"04_svd_explained_variance.png")
    fig,ax=plt.subplots(figsize=(11,6))
    sorted_df=df.sort_values("probe_fit_seconds")
    ax.barh(sorted_df.representation,sorted_df.probe_fit_seconds,color="#597e8d")
    ax.set(xlabel="Probe classifier training seconds",title="Computational efficiency on identical training data")
    save(fig,"05_probe_training_time.png")
