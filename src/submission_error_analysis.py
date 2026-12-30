"""Derive traceable study examples from frozen predictions, never score or fit models."""
from pathlib import Path
import pandas as pd

NEUTRAL={"business","education","technology-news","automobile","entertainment","khel"}

def error_examples(test, errors, model_id, original, count=3):
    required={"article_id","actual_label","predicted_label","test_row_index","word_count","score_kind","predicted_class_score","top_two_score_gap","contains_latin"}
    if not required<=set(errors):raise ValueError("Frozen error table lacks required fields")
    # Prefer non-sensitive topic pairs and choose distinct rows deterministically.
    acceptable=errors[errors.actual_label.isin(NEUTRAL)&errors.predicted_label.isin(NEUTRAL)]
    picked=acceptable.sort_values(["top_two_score_gap","test_row_index"]).head(count)
    from src.data_validation import text_hash
    original_by_id={text_hash(t): (t,l) for t,l in zip(original.text,original.labels)}
    if len(original_by_id)!=len(original):raise ValueError("Original test article IDs are not unique")
    records=[]
    for r in picked.itertuples(index=False):
        i=int(r.test_row_index)
        if i<0 or i>=len(test):raise ValueError("Frozen error index outside test")
        item=test.iloc[i]
        if str(item.article_id)!=str(r.article_id) or item.labels!=r.actual_label or r.actual_label==r.predicted_label:
            raise ValueError("Frozen error identity or label mismatch")
        raw=original_by_id.get(str(r.article_id))
        if raw is None or raw[1]!=r.actual_label:raise ValueError("Original article mapping does not match frozen prediction")
        possible=["Overlapping topical vocabulary or multi-topic category boundaries (hypothesis)."]
        if int(r.word_count)<=10:possible.append("Short input provides little context.")
        if str(r.contains_latin).lower()=="true":possible.append("Latin-script terms are present; code-mixing may affect features.")
        records.append({"model_id":model_id,"test_row_index":i,"article_id":str(r.article_id),
                       "original_hindi_text":str(raw[0]),"normalized_text":str(item.text),"actual_label":r.actual_label,"predicted_label":r.predicted_label,
                       "score_kind":r.score_kind,"predicted_class_score":float(r.predicted_class_score),
                       "top_two_score_gap":float(r.top_two_score_gap),"word_count":int(r.word_count),
                       "contains_latin":str(r.contains_latin).lower()=="true",
                       "possible_reason":" ".join(possible),"interpretation":"Observed flags and hypotheses, not human-verified semantic diagnosis."})
    return records
