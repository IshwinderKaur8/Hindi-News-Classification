"""Independent-test metrics, uncertainty, and privacy-conscious error analysis."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score, roc_curve
from src.dnn_training import metrics_from_confusion
from src.ml_evaluation import score_outputs


def matrix_counts(y,pred,k):
    y=np.asarray(y);pred=np.asarray(pred)
    if (y.ndim!=1 or pred.shape!=y.shape or not len(y) or not np.issubdtype(y.dtype,np.integer)
            or not np.issubdtype(pred.dtype,np.integer) or min(y.min(),pred.min())<0
            or max(y.max(),pred.max())>=k):
        raise ValueError("Invalid encoded test predictions/labels")
    return np.bincount(y*k+pred,minlength=k*k).reshape(k,k)


def evaluate_scores(y,pred,scores,kind,labels):
    """OvR AUC accepts probability values or raw decision margins; no fake probabilities."""
    k=len(labels);cm=matrix_counts(y,pred,k);metrics,per_class=metrics_from_confusion(cm)
    scores=np.asarray(scores)
    if scores.shape!=(len(y),k) or not np.isfinite(scores).all():raise ValueError("Invalid score array")
    aucs={};curves={}
    for i,label in enumerate(labels):
        actual=y==i
        if not actual.any() or actual.all():raise ValueError("All test labels must have support")
        aucs[label]=float(roc_auc_score(actual,scores[:,i]))
        fpr,tpr,_=roc_curve(actual,scores[:,i]);curves[label]=(fpr,tpr)
    metrics["roc_auc_ovr_macro"]=float(np.mean(list(aucs.values())))
    metrics.update({"categorical_log_loss":None,"brier_multiclass":None,"ece_10_bin":None})
    if kind=="predict_proba":
        p=scores.astype(np.float64)
        if (p.min()<-1e-7 or p.max()>1+1e-7 or not np.allclose(p.sum(1),1,atol=1e-5,rtol=0)):
            raise ValueError("Invalid multiclass probabilities")
        p=np.clip(p,0,1);p/=p.sum(1,keepdims=True)
        metrics["categorical_log_loss"]=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-15,1)).mean())
        onehot=np.eye(k)[y];metrics["brier_multiclass"]=float(np.square(p-onehot).sum(1).mean())
        conf=p[np.arange(len(y)),pred];correct=(pred==y);bins=np.minimum((conf*10).astype(int),9)
        ece=0.
        for i in range(10):
            mask=bins==i
            if mask.any():ece+=mask.mean()*abs(conf[mask].mean()-correct[mask].mean())
        metrics["ece_10_bin"]=float(ece)
    elif kind!="decision_function":raise ValueError(f"Unexpected score kind: {kind}")
    per=pd.DataFrame({"label":labels,**per_class,"ovr_auc":[aucs[l] for l in labels]})
    return metrics,cm,per,curves


def infer_classifier(model,x):
    """Measure hard prediction and score generation separately."""
    start=time.perf_counter();pred=np.asarray(model.predict(x));hard=time.perf_counter()-start
    start=time.perf_counter();scores,kind=score_outputs(model,x);score=time.perf_counter()-start
    return pred,scores,kind,hard,score


def infer_dnn(model,x,batch_size=1024):
    start=time.perf_counter();scores=model.predict_proba(x,batch_size);pred=scores.argmax(1)
    hard=time.perf_counter()-start
    return pred,scores,"predict_proba",hard,0.


def zero_rows(x):
    if sparse.issparse(x):return np.asarray(x.getnnz(axis=1)==0).reshape(-1)
    return np.all(np.asarray(x)==0,axis=1)


def prediction_table(test,y,pred,scores,kind,labels,zeros):
    label_arr=np.asarray(labels);rank=np.sort(scores,axis=1)
    words=test.text.str.split().str.len().to_numpy()
    latin=test.text.str.contains(r"[A-Za-z]",regex=True).to_numpy()
    return pd.DataFrame({"test_row_index":np.arange(len(test)),"article_id":test.article_id,
                         "actual_label":label_arr[y],"predicted_label":label_arr[pred],"correct":pred==y,
                         "score_kind":kind,"predicted_class_score":scores[np.arange(len(y)),pred],
                         "top_two_score_gap":rank[:,-1]-rank[:,-2],"word_count":words,
                         "contains_latin":latin,"zero_feature_row":zeros,
                         **{f"score_{label}":scores[:,i] for i,label in enumerate(labels)}})


def error_tables(predictions):
    """Observed flags, not fabricated semantic diagnoses; source text remains local."""
    errors=predictions.loc[~predictions.correct].copy()
    errors["short_text_10_words_or_less"]=errors.word_count<=10
    errors["low_probability_below_0_50"]=(errors.score_kind=="predict_proba")&(errors.predicted_class_score<.5)
    errors["top_two_gap_lowest_quartile"]=errors.top_two_score_gap<=predictions.top_two_score_gap.quantile(.25)
    errors["manual_reason"]=""
    # Data-driven pair frequency with denominator of true-category support.
    support=predictions.groupby("actual_label").size()
    pairs=errors.groupby(["actual_label","predicted_label"]).size().rename("errors").reset_index()
    pairs["true_class_support"]=pairs.actual_label.map(support)
    pairs["fraction_of_true_class"]=pairs.errors/pairs.true_class_support
    pairs=pairs.sort_values(["errors","actual_label","predicted_label"],ascending=[False,True,True])
    binned=pd.cut(predictions.word_count,[-1,10,30,100,np.inf],labels=["0–10","11–30","31–100",">100"])
    bins=(predictions.assign(length_bin=binned).groupby("length_bin",observed=False)
          .correct.agg(["size","sum"]).rename(columns={"size":"support","sum":"correct"}).reset_index())
    bins["errors"]=bins.support-bins.correct
    bins["error_rate"]=np.divide(bins.errors,bins.support,out=np.full(len(bins),np.nan),where=bins.support!=0)
    flags=[]
    for name,mask in [("short_text",predictions.word_count<=10),("contains_latin",predictions.contains_latin),
                      ("zero_feature_row",predictions.zero_feature_row)]:
        for val in (True,False):
            subset=predictions[mask==val];n=len(subset);wrong=int((~subset.correct).sum())
            flags.append({"flag":name,"flag_value":val,"support":n,"errors":wrong,"error_rate":wrong/n if n else None})
    # Deterministic case sample, up to 2 errors from each of the top 10 confusion pairs.
    review=[]
    for pair in pairs.head(10).itertuples(index=False):
        e=errors[(errors.actual_label==pair.actual_label)&(errors.predicted_label==pair.predicted_label)]
        review.append(e.sort_values(["top_two_score_gap","test_row_index"],ascending=[True,True]).head(2))
    sample=pd.concat(review,ignore_index=True) if review else errors.head(0)
    return errors,pairs,bins,pd.DataFrame(flags),sample


def paired_stratified_bootstrap(y,pred_a,pred_b,k,repeats=1000,seed=551):
    """Paired resampling within true labels; intervals conditional on this fitted pair."""
    y=np.asarray(y);a=np.asarray(pred_a);b=np.asarray(pred_b)
    matrix_counts(y,a,k);matrix_counts(y,b,k)
    strata=[np.flatnonzero(y==c) for c in range(k)]
    rng=np.random.default_rng(seed);values=np.empty((repeats,6),dtype=float)
    for j in range(repeats):
        i=np.concatenate([rng.choice(s,size=len(s),replace=True) for s in strata])
        aa=metrics_from_confusion(matrix_counts(y[i],a[i],k))[0]
        bb=metrics_from_confusion(matrix_counts(y[i],b[i],k))[0]
        values[j]=[aa["accuracy"],bb["accuracy"],bb["accuracy"]-aa["accuracy"],
                   aa["macro_f1"],bb["macro_f1"],bb["macro_f1"]-aa["macro_f1"]]
    cols=("accuracy_ml","accuracy_dnn","accuracy_dnn_minus_ml","macro_f1_ml","macro_f1_dnn","macro_f1_dnn_minus_ml")
    return {name:{"lower_95":float(np.quantile(values[:,i],.025)),"upper_95":float(np.quantile(values[:,i],.975))}
            for i,name in enumerate(cols)}
