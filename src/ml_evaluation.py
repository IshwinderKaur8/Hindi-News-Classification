"""Cross-validation summaries and validation-only classifier evaluation."""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
    make_scorer,classification_report,confusion_matrix,roc_auc_score,roc_curve)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def canonical_params(params):
    return json.dumps(params,sort_keys=True,ensure_ascii=False,separators=(",",":"))


SCORING={
    "macro_f1":make_scorer(f1_score,average="macro",zero_division=0),
    "accuracy":"accuracy",
    "weighted_f1":make_scorer(f1_score,average="weighted",zero_division=0),
}


def aggregate_candidates(rows,folds):
    """Equivalent mean/population std of a traditional multi-fold GridSearchCV."""
    table=pd.DataFrame(rows)
    out=[]
    for (name,params),g in table.groupby(["model_id","params_json"],sort=True):
        if sorted(g.fold.tolist())!=list(range(1,folds+1)):
            raise ValueError(f"Incomplete/duplicated fold scores: {name}, {params}")
        item={"model_id":name,"params_json":params,"folds":folds}
        for metric in ("macro_f1","accuracy","weighted_f1","fit_seconds","score_seconds"):
            values=g[metric].to_numpy(dtype=float)
            if not np.isfinite(values).all(): raise ValueError(f"Nonfinite CV {metric}")
            item[f"mean_{metric}"]=float(values.mean())
            item[f"std_{metric}"]=float(values.std(ddof=0))
        item["total_fit_seconds"]=float(g.fit_seconds.sum())
        out.append(item)
    result=pd.DataFrame(out).sort_values(
        ["model_id","mean_macro_f1","std_macro_f1","params_json"],ascending=[True,False,True,True]).reset_index(drop=True)
    result["rank_macro_f1"]=result.groupby("model_id").cumcount()+1
    return result


def score_outputs(model,x):
    """Probabilities when supplied; uncalibrated SVM margins for one-vs-rest AUC."""
    if hasattr(model,"predict_proba"):
        return np.asarray(model.predict_proba(x)), "predict_proba"
    if hasattr(model,"decision_function"):
        values=np.asarray(model.decision_function(x))
        if values.ndim==1: values=np.column_stack((-values,values))
        return values,"decision_function"
    return None,None


def evaluate_validation(model,x,y,classes):
    start=time.perf_counter(); pred=np.asarray(model.predict(x)); predict_seconds=time.perf_counter()-start
    start=time.perf_counter(); scores,score_kind=score_outputs(model,x); score_seconds=time.perf_counter()-start
    expected=np.arange(len(classes))
    if not np.array_equal(model.classes_,expected):
        raise ValueError("Estimator classes do not match frozen label order")
    metrics={
        "validation_accuracy":float(accuracy_score(y,pred)),
        "validation_macro_precision":float(precision_score(y,pred,average="macro",zero_division=0)),
        "validation_macro_recall":float(recall_score(y,pred,average="macro",zero_division=0)),
        "validation_macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),
        "validation_weighted_precision":float(precision_score(y,pred,average="weighted",zero_division=0)),
        "validation_weighted_recall":float(recall_score(y,pred,average="weighted",zero_division=0)),
        "validation_weighted_f1":float(f1_score(y,pred,average="weighted",zero_division=0)),
        "validation_classifier_predict_seconds":float(predict_seconds),
        "validation_classifier_predict_ms_per_article":float(1000*predict_seconds/len(y)),
        "validation_score_seconds":float(score_seconds),
        "score_kind":score_kind,
    }
    curves={}
    if scores is not None and scores.shape==(len(y),len(classes)) and np.isfinite(scores).all():
        aucs={}
        for i,label in enumerate(classes):
            truth=(y==i).astype(int)
            if len(np.unique(truth))<2: continue
            aucs[label]=float(roc_auc_score(truth,scores[:,i]))
            fpr,tpr,_=roc_curve(truth,scores[:,i])
            curves[label]=(fpr,tpr)
        metrics["validation_macro_ovr_auc"]=float(np.mean(list(aucs.values()))) if aucs else None
        metrics["validation_class_ovr_auc"]=aucs
    else:
        metrics["validation_macro_ovr_auc"]=None
        metrics["validation_class_ovr_auc"]={}
        scores=None
    detail=classification_report(y,pred,labels=expected,target_names=classes,zero_division=0,output_dict=True)
    matrix=confusion_matrix(y,pred,labels=expected)
    return metrics,detail,matrix,pred,scores,curves


def save_plot(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def generate_plots(table,cv_best,matrices,reports,curves,labels,model_names,plots):
    plots=Path(plots); plots.mkdir(parents=True,exist_ok=True)
    sns.set_theme(style="whitegrid")
    ordered=table.sort_values("validation_macro_f1")
    names=[model_names[x] for x in ordered.model_id]
    fig,ax=plt.subplots(figsize=(11,6))
    x=np.arange(len(ordered)); width=.34
    ax.barh(x-width/2,ordered.validation_accuracy,width,label="Accuracy",color="#487c9a")
    ax.barh(x+width/2,ordered.validation_macro_f1,width,label="Macro F1",color="#469c83")
    ax.set(yticks=x,yticklabels=names,xlim=(0,1),xlabel="Validation score",title="Traditional classifiers — external validation")
    ax.legend(loc="lower right")
    save_plot(fig,plots/"01_validation_performance.png")
    fig,ax=plt.subplots(figsize=(10,5.5))
    c=cv_best.sort_values("mean_macro_f1")
    ax.barh([model_names[x] for x in c.model_id],c.mean_macro_f1,xerr=c.std_macro_f1,color="#577f9b",capsize=4)
    ax.set(xlim=(0,1),xlabel="CV Macro F1 (mean ± population standard deviation)",title="Training-fold hyperparameter selection")
    save_plot(fig,plots/"02_cv_macro_f1.png")
    for col,fname,label,title in [
        ("classifier_fit_seconds","03_training_time.png","Seconds","Final classifier fit time, shared features excluded"),
        ("validation_classifier_predict_ms_per_article","04_inference_time.png","Milliseconds per article","Validation classifier prediction latency, shared features excluded"),
    ]:
        fig,ax=plt.subplots(figsize=(10,5.5))
        c=table.sort_values(col)
        ax.barh([model_names[x] for x in c.model_id],c[col],color="#60869a")
        ax.set(xlabel=label,title=title)
        save_plot(fig,plots/fname)
    for name,matrix in matrices.items():
        fig,ax=plt.subplots(figsize=(10,8))
        sns.heatmap(matrix,annot=True,fmt="d",cmap="Blues",xticklabels=labels,yticklabels=labels,ax=ax)
        ax.set(xlabel="Predicted label",ylabel="True label",title=f"{model_names[name]} — validation confusion matrix")
        ax.tick_params(axis="x",rotation=45)
        ax.tick_params(axis="y",rotation=0)
        save_plot(fig,plots/f"confusion_{name}.png")
    f1=pd.DataFrame({model_names[name]:[reports[name][label]["f1-score"] for label in labels] for name in reports},index=labels)
    fig,ax=plt.subplots(figsize=(12,7))
    sns.heatmap(f1,annot=True,fmt=".3f",vmin=0,vmax=1,cmap="YlGnBu",ax=ax)
    ax.set(xlabel="Classifier",ylabel="Category",title="Per-class validation F1-score")
    ax.tick_params(axis="x",rotation=30); ax.tick_params(axis="y",rotation=0)
    save_plot(fig,plots/"05_per_class_f1.png")
    best=table.sort_values(["validation_macro_f1","cv_macro_f1_mean","model_id"],ascending=[False,False,True]).iloc[0].model_id
    if curves[best]:
        fig,ax=plt.subplots(figsize=(9,7))
        ax.plot([0,1],[0,1],"--",color="gray",lw=1)
        for label,(fpr,tpr) in curves[best].items(): ax.plot(fpr,tpr,label=label,lw=1.25)
        ax.set(xlim=(0,1),ylim=(0,1.02),xlabel="False positive rate",ylabel="True positive rate",
               title=f"{model_names[best]} — validation one-vs-rest ROC")
        ax.legend(fontsize=8,loc="lower right")
        save_plot(fig,plots/"06_best_validation_roc.png")
