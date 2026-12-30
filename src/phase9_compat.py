"""Phase 9 numeric dtype compatibility for error tables."""
import numpy as np
import pandas as pd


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
    # An empty label Series can keep Arrow string dtype after map().
    # Construct numeric arrays explicitly, even when the model made no errors.
    counts=np.fromiter((int(support.loc[label]) for label in pairs.actual_label),
                       dtype=np.int64,count=len(pairs))
    pairs["true_class_support"]=counts
    pairs["fraction_of_true_class"]=np.divide(
        pairs.errors.to_numpy(dtype=np.float64),counts,
        out=np.full(len(pairs),np.nan,dtype=np.float64),where=counts!=0)
    pairs=pairs.sort_values(["errors","actual_label","predicted_label"],ascending=[False,True,True])
    binned=pd.cut(predictions.word_count,[-1,10,30,100,np.inf],labels=["0–10","11–30","31–100",">100"])
    bins=(predictions.assign(length_bin=binned).groupby("length_bin",observed=False)
          .correct.agg(["size","sum"]).rename(columns={"size":"support","sum":"correct"}).reset_index())
    bins["errors"]=bins.support-bins.correct
    bin_support=bins.support.to_numpy(dtype=np.int64)
    bins["error_rate"]=np.divide(bins.errors.to_numpy(dtype=np.float64),bin_support,
                                out=np.full(len(bins),np.nan),where=bin_support!=0)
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


