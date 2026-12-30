"""Premium light-theme UI; existing Phase 10 inference and evaluation logic preserved."""
from pathlib import Path
import json

import pandas as pd
import streamlit as st

from src.data_validation import file_hash
from src.phase10_inference import (
    SUMMARY, DISPLAY, EXAMPLES, MAX_CHARS, DeploymentError, InputError,
    label_text, verify_deployment, load_predictor, predict_article,
)
from src.phase10_ui import (
    install_style, topbar, sidebar, empty_result, footer, key_values, flow,
    prediction_heading, score_chart, comparison_chart, per_class_chart, confusion_chart,
)

ROOT=Path(__file__).resolve().parent
PAGES=["Classify news","Evaluation","Deployment details"]
st.set_page_config(page_title="Hindi News Classification",page_icon="ह",layout="wide",
                   initial_sidebar_state="auto")

@st.cache_resource(show_spinner="Verifying Phase 9 deployment and loading fitted models…")
def load_bundle(root, summary_sha256):
    context=verify_deployment(root)
    if context.summary_sha256!=summary_sha256:
        raise DeploymentError("Summary changed during startup. Restart the application.")
    return context,{mid:load_predictor(context,mid) for mid in context.model_ids}

def percent(value):
    return f"{value:.2%}"

def name(ctx, mid):
    return ctx.candidates[mid]["name"]

def result_summary(ctx,result):
    probability=result["score_kind"]=="predict_proba"
    prediction_heading(name(ctx,result["model_id"]),"Softmax probability" if probability else "Decision margin")
    for warning in result["warnings"]:
        st.warning(warning)
    if result["status"]!="PREDICTED":
        st.info("No category returned.")
        return
    predicted=next(row for row in result["scores"] if row["predicted"])
    st.success(f"Predicted category: **{label_text(result['predicted_label'])}**")
    with st.container(key=f"result_metrics_{result['model_id']}"):
        a,b=st.columns(2)
        a.metric("Model probability" if probability else "Decision margin",
                 percent(predicted["score"]) if probability else f"{predicted['score']:.3f}")
        b.metric("Inference time",f"{result['inference_ms']:.1f} ms")
    st.caption(f"{result['word_count']} normalized words")
    if probability:
        st.caption("Softmax outputs sum to 1; they are not necessarily calibrated confidence.")
    else:
        st.caption("Signed, uncalibrated SVM decision margins — not probabilities.")

def result_detail(ctx,result):
    if result["status"]!="PREDICTED":
        st.info(f"{name(ctx,result['model_id'])}: no usable features; no scores to display.")
        return
    probability=result["score_kind"]=="predict_proba"
    unit="Probability" if probability else "Decision margin"
    st.subheader(name(ctx,result["model_id"]))
    chart_frame=pd.DataFrame([{"Category":DISPLAY.get(r["label"],(r["label"],))[0],
                               "Score":r["score"],"Predicted":r["predicted"]} for r in result["scores"]])
    st.caption(f"{unit} by news category · green indicates the prediction.")
    st.altair_chart(score_chart(chart_frame,unit,probability),width="stretch",theme=None)
    with st.expander("All category scores"):
        table=pd.DataFrame([{"Category":label_text(r["label"]),unit:r["score"],"Prediction":r["predicted"]}
                            for r in result["scores"]])
        st.dataframe(table,hide_index=True,width="stretch",column_config={unit:st.column_config.NumberColumn(format="%.4f")})
    if result["explanation"]:
        st.markdown("#### Word-level explanation")
        explanation=pd.DataFrame(result["explanation"]).rename(columns={"token":"Word","score_change":"Score decrease after removal"})
        st.dataframe(explanation,hide_index=True,width="stretch",
                     column_config={"Score decrease after removal":st.column_config.NumberColumn(format="%.5f")})
        with st.expander("How the explanation works"):
            st.write("Remove all occurrences of one sampled word, rerun the same fitted model, and measure the change in the original predicted-class score. Positive change means supportive; negative change means the score increased after removal. Up to 12 distinct words are sampled. This is a local sensitivity explanation, not proof of causation.")

def reset_article(text=""):
    st.session_state["news_input"]=text
    st.session_state["saved_article"]=text
    st.session_state.pop("prediction_results",None)
    st.session_state.pop("submission_error",None)

def prediction_page(ctx,predictors):
    st.title("Hindi News Classification")
    st.caption("Classify Hindi headlines and articles into news topics with the verified models.")
    left,right=st.columns([1.55,1],gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Classify a Hindi news headline or article")
            with st.container(key="example_controls"):
                sample_col,load_col,clear_col=st.columns([2.7,1,0.85],vertical_alignment="bottom")
                with sample_col:
                    sample=st.selectbox("Example headline",[""]+[k for k in EXAMPLES if k in ctx.labels],
                                        format_func=lambda k:"Choose an example" if not k else label_text(k),
                                        key="sample_choice")
                with load_col:
                    st.button("Use example",disabled=not sample,width="stretch",
                              on_click=reset_article,args=(EXAMPLES[sample] if sample else "",))
                with clear_col:
                    st.button("Clear",width="stretch",on_click=reset_article)
            if "news_input" not in st.session_state:
                st.session_state["news_input"]=st.session_state.get("saved_article","")
            with st.form("prediction_form",border=False):
                text=st.text_area("Hindi text",height=208,max_chars=MAX_CHARS,key="news_input",
                                  placeholder="यहाँ समाचार शीर्षक या लेख लिखें…",
                                  help=f"Enter Devanagari Hindi, up to {MAX_CHARS:,} characters. Text stays on your computer.")
                model_options=list(ctx.model_ids)
                remembered=st.session_state.get("saved_model",ctx.default_id)
                remembered=remembered if remembered in model_options else ctx.default_id
                model_id=st.selectbox("Classifier",model_options,
                                      index=model_options.index(remembered),
                                      format_func=lambda mid:name(ctx,mid)+(" — default" if mid==ctx.default_id else ""),
                                      help="Default model selected exclusively by validation Macro-F1.")
                left_opt,right_opt=st.columns(2)
                with left_opt:
                    compare=st.checkbox("Compare frozen ML and DNN",value=st.session_state.get("saved_compare",False),
                                        help="Run both validation-selected models on the same input.")
                with right_opt:
                    explain=st.checkbox("Explain prediction",value=st.session_state.get("saved_explain",True),
                                        help="Measure the effect of removing individual words.")
                submitted=st.form_submit_button("Classify article",type="primary",width="stretch")
            st.caption("Local inference · Article text is not written to project files.")
    if submitted:
        st.session_state["saved_article"]=text
        st.session_state["saved_model"]=model_id
        st.session_state["saved_compare"]=compare
        st.session_state["saved_explain"]=explain
        st.session_state.pop("prediction_results",None)
        st.session_state.pop("submission_error",None)
        ids=tuple(dict.fromkeys((model_id,ctx.plan["primary_ml_id"],ctx.plan["primary_dnn_id"]))) if compare else (model_id,)
        try:
            with st.spinner("Transforming text and predicting…"):
                results=[predict_article(predictors[mid],text,with_explanation=explain) for mid in ids]
            st.session_state["prediction_results"]={"signature":ctx.plan["run_signature"],"results":results}
        except InputError as exc:
            st.session_state["submission_error"]=str(exc)
        except Exception as exc:
            st.session_state["submission_error"]=f"Prediction failed: {exc}. Check the Phase 10 preflight."
    stored=st.session_state.get("prediction_results")
    results=stored["results"] if stored and stored["signature"]==ctx.plan["run_signature"] else []
    with right:
        with st.container(border=True):
            st.subheader("Prediction")
            if st.session_state.get("submission_error"):
                st.error(st.session_state["submission_error"])
            if results:
                st.caption("Results from the most recent submission. Submit again after editing.")
                for i,result in enumerate(results):
                    if i:st.divider()
                    result_summary(ctx,result)
                st.caption("Inference time includes normalization, feature transformation and scoring; model loading and explanation are excluded.")
                safe=[{k:v for k,v in r.items() if k!="explanation"} for r in results]
                st.download_button("Download prediction scores (JSON)",json.dumps(safe,ensure_ascii=False,indent=2),
                                   file_name="hindi_news_prediction.json",mime="application/json",width="stretch",on_click="ignore")
            else:
                empty_result(name(ctx,ctx.default_id))
            st.caption("Topic classification does not verify the truth of a news article.")
    if results:
        st.divider()
        st.header("Prediction analysis")
        st.caption("Review each model's complete score distribution and optional word-level explanation.")
        columns=st.columns(len(results),gap="large") if len(results)>1 else [st.container()]
        for col,result in zip(columns,results):
            with col:result_detail(ctx,result)
    footer("Predictions use frozen train-fitted artifacts. Model selection and explanation settings apply to the submitted article.")

def metrics_page(ctx):
    s=ctx.summary
    st.title("Model evaluation")
    st.subheader("Frozen independent-test results")
    st.caption("The deployment model was selected on validation Macro-F1 before the independent test was opened. Test metrics are descriptive.")
    models=(s["best_traditional_validation_selected"],s["best_dnn_validation_selected"])
    for col,r in zip(st.columns(2,gap="medium"),models):
        with col:
            with st.container(border=True):
                prediction_heading(r["name"],"Default deployment" if r["model_id"]==ctx.default_id else "Validation-selected model")
                with st.container(key=f"overview_metrics_{r['model_id']}"):
                    a,b,c=st.columns(3)
                    a.metric("Test Macro-F1",percent(r["test_macro_f1"]))
                    b.metric("Validation Macro-F1",percent(r["validation_macro_f1"]))
                    c.metric("Test accuracy",percent(r["test_accuracy"]))
    st.divider()
    st.header(f"All {s['models_evaluated']} frozen candidates")
    rows=pd.DataFrame([{"Model":r["name"],"Model ID":r["model_id"],"Group":r["group"],
                        "Validation Macro-F1":r["validation_macro_f1"],"Test Macro-F1":r["test_macro_f1"],
                        "Test accuracy":r["test_accuracy"],"Macro ROC-AUC":r["test_roc_auc_ovr_macro"],
                        "Test ms/article (estimated)":r["test_estimated_pipeline_predict_ms_per_article"]}
                       for r in s["models"]]).sort_values(["Validation Macro-F1","Model ID"],ascending=[False,True])
    group_choices=list(dict.fromkeys(rows["Group"]))
    filters,export=st.columns([3,1.15],vertical_alignment="bottom")
    with filters:
        groups=st.multiselect("Experiment groups",group_choices,default=group_choices,
                              format_func=lambda g:g.replace("_"," ").capitalize(),
                              help="Filter only the displayed comparison, not the deployment selection.")
    shown=rows[rows["Group"].isin(groups)]
    with export:
        st.download_button("Download comparison (CSV)",shown.to_csv(index=False),
                           "phase9_comparison_view.csv","text/csv",disabled=shown.empty,width="stretch",on_click="ignore")
    if not shown.empty:
        st.caption(f"Showing {len(shown)} of {len(rows)} candidates · sorted by validation Macro-F1.")
        table_tab,chart_tab=st.tabs(["Comparison table","Macro-F1 chart"])
        with table_tab:
            st.dataframe(shown,hide_index=True,width="stretch",height=min(710,72+35*len(shown)),
                         column_config={k:st.column_config.NumberColumn(format="%.4f") for k in
                                        ["Validation Macro-F1","Test Macro-F1","Test accuracy","Macro ROC-AUC","Test ms/article (estimated)"]})
        with chart_tab:
            st.altair_chart(comparison_chart(shown),width="stretch",theme=None)
    else:
        st.info("Select at least one experiment group.")
    st.divider()
    st.header("Per-category evaluation")
    mid=st.selectbox("Detailed model report",list(ctx.model_ids),format_func=lambda m:name(ctx,m))
    try:
        per=ctx.metric_csv(mid,"per_class_metrics.csv")
        cm=ctx.metric_csv(mid,"confusion_matrix.csv")
        ptab,mtab=st.tabs(["Class metrics","Confusion matrix"])
        with ptab:
            st.altair_chart(per_class_chart(per),width="stretch",theme=None)
            st.dataframe(per,hide_index=True,width="stretch")
        with mtab:
            st.caption("Rows are actual labels; columns are predictions. Hover over a cell for its count.")
            st.altair_chart(confusion_chart(cm),width="stretch",theme=None)
            with st.expander("Exact confusion matrix counts"):
                st.dataframe(cm.set_index("actual_label"),width="stretch")
    except Exception as exc:
        st.error(f"Unable to read the frozen aggregate reports: {exc}")
    st.divider()
    st.header("Paired uncertainty · DNN minus ML")
    intervals=s["paired_bootstrap"]["intervals"]
    for col,(metric,title) in zip(st.columns(2),(("macro_f1_dnn_minus_ml","Macro-F1"),("accuracy_dnn_minus_ml","Accuracy"))):
        r=intervals[metric]
        with col:
            with st.container(border=True):
                st.metric(title,f"[{100*r['lower_95']:.2f}, {100*r['upper_95']:.2f}] pp")
                st.caption("95% stratified bootstrap interval")
    footer("Intervals reflect sampling variability on this fitted pair and test split; they do not measure variation across training seeds or new news sources.")

def details_page(ctx):
    s=ctx.summary;model=ctx.candidates[ctx.default_id]
    st.title("Deployment details")
    st.subheader("Deployment and reproducibility")
    st.caption("Inspect the frozen models, data split, inference contract, and runtime compatibility.")
    with st.container(border=True):
        st.subheader("Dataset partitions")
        with st.container(key="overview_metrics_partitions"):
            for col,key in zip(st.columns(3),("train","val","test")):
                col.metric({"train":"Training rows","val":"Validation rows","test":"Test rows"}[key],f"{s['input_rows'][key]:,}")
    st.divider()
    main,side=st.columns([1.35,1],gap="large")
    with main:
        st.header("Default classifier")
        key_values([("Model",model["name"]),("Feature representation",model["feature_representation"]),
                    ("Feature dimensions",model["feature_dimensions"]),("Score type",model["score_kind"]),
                    ("Selection criterion","Validation Macro-F1")])
        st.subheader("Inference pipeline")
        flow()
    with side:
        with st.container(border=True):
            st.subheader("Model integrity")
            st.success("Frozen models verified")
            st.caption("SHA-256 verification of the Phase 9 plan, manifest and selected model artifacts.")
            st.markdown("**Frozen evaluation signature**")
            st.code(ctx.plan["run_signature"],language=None,wrap_lines=True)
            if ctx.runtime_warnings:
                for warning in ctx.runtime_warnings:st.warning(warning)
            else:st.caption("No recorded runtime-version differences.")
    st.divider()
    st.header("Supported categories")
    st.dataframe(pd.DataFrame([{"Label":label,"Category":label_text(label)} for label in ctx.labels]),
                 hide_index=True,width="stretch")
    st.divider()
    st.header("Scope and limitations")
    st.write("This is a closed-set Hindi news topic classifier. It does not verify article truth, predict future events, identify sources, or reliably recognize unseen topics and languages.")
    for item in s["limitations"]:st.markdown(f"- {item}")
    footer("UCS551 · Conversational AI / Accelerated Data Science · Local, read-only deployment.")

def main():
    install_style()
    try:
        context,predictors=load_bundle(str(ROOT),file_hash(ROOT/SUMMARY))
    except Exception as exc:
        st.title("Hindi News Classification")
        st.error(f"Deployment unavailable: {exc}")
        st.info("Use the same environment as Phase 9. Run python run_phase10.py --check-only and restore the original verified artifacts if needed.")
        st.stop()
    with st.sidebar:
        page=sidebar(context,name(context,context.default_id),PAGES)
    topbar(page,len(context.labels))
    if page=="Classify news":prediction_page(context,predictors)
    elif page=="Evaluation":metrics_page(context)
    else:details_page(context)

main()
