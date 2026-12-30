"""Presentation primitives for the existing Phase 10 Streamlit application."""
from pathlib import Path
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

BLUE="#2868D7"
GREEN="#16A085"
TEXT="#17243A"
MUTED="#64748B"
BORDER="#E8EDF3"
FONT="Inter, Segoe UI, Noto Sans Devanagari, Arial, sans-serif"
CSS_PATH=Path(__file__).parent/"phase10_ui_assets/design.css"

def install_style():
    st.html("<style>"+CSS_PATH.read_text(encoding="utf-8")+"</style>")

def topbar(page,number):
    st.html(f'<header class="hn-topbar"><div class="hn-crumb"><span>Hindi News Classification</span><span aria-hidden="true">/</span><strong>{escape(page)}</strong></div><div class="hn-meta"><span>{number} categories</span><span class="hn-chip"><i class="hn-dot" aria-hidden="true"></i>Local deployment</span></div></header>')

def sidebar(context, display_name, pages):
    st.html('<div class="hn-brand"><span class="hn-mark" aria-hidden="true">ह</span><div><strong>Hindi News</strong><small>Classification workspace</small></div></div>')
    # Radio uses native keyboard interaction, retains the Phase 10 routes and labels.
    page=st.radio("Navigation",pages,key="workspace_navigation")
    warnings=getattr(context,"runtime_warnings",())
    warning_text='<strong>Runtime notice</strong><span>See Deployment details for package-version differences.</span>' if warnings else ""
    st.html(f'<div class="hn-sidebar-note"><span class="hn-chip"><i class="hn-dot" aria-hidden="true"></i>Frozen models verified</span><strong>Default classifier</strong><span>{escape(display_name)}</span><strong>Course</strong><span>UCS551 · Accelerated Data Science</span>{warning_text}</div>')
    return page

def empty_result(model):
    st.html(f'<div class="hn-empty" role="status"><strong>Ready to classify</strong><p>Submit a Hindi headline or article to see the category, model score, and supporting evidence.</p></div><dl class="hn-kv"><div><dt>Default model</dt><dd>{escape(model)}</dd></div><div><dt>Processing</dt><dd>On-device</dd></div></dl>')

def footer(text):
    st.html(f'<footer class="hn-footer">{escape(text)}</footer>')

def key_values(pairs):
    items="".join(f"<div><dt>{escape(str(key))}</dt><dd>{escape(str(value))}</dd></div>" for key,value in pairs)
    st.html(f'<dl class="hn-kv">{items}</dl>')

def prediction_heading(name,kind):
    st.html(f'<div class="hn-pred-header"><strong>{escape(name)}</strong><span>{escape(kind)}</span></div>')

def flow():
    st.html('<div class="hn-flow" aria-label="Inference pipeline"><span>Hindi text</span><b aria-hidden="true">→</b><span>Phase 3 normalization</span><b aria-hidden="true">→</b><span>Frozen TF-IDF / SVD</span><b aria-hidden="true">→</b><span>Fitted classifier</span><b aria-hidden="true">→</b><span>Category + scores</span></div>')

def style_chart(chart):
    return (chart.configure_view(stroke=None)
            .configure_axis(labelFont=FONT,titleFont=FONT,labelFontSize=11,titleFontSize=11,
                            labelColor=MUTED,titleColor=MUTED,domainColor=BORDER,gridColor=BORDER,
                            tickColor=BORDER,labelPadding=6,titlePadding=10)
            .configure_legend(labelFont=FONT,titleFont=FONT,labelColor=MUTED,titleColor=TEXT,
                              labelFontSize=11,titleFontSize=11,orient="top"))

def score_chart(frame,unit,probability):
    order=frame.sort_values("Score",ascending=False)["Category"].tolist()
    scale=alt.Scale(domain=[0,1]) if probability else alt.Scale(zero=True)
    fmt=".0%" if probability else ".2f"
    bars=alt.Chart(frame).mark_bar(cornerRadiusEnd=3,size=15).encode(
        y=alt.Y("Category:N",sort=order,title=None,axis=alt.Axis(labelLimit=150)),
        x=alt.X("Score:Q",title=unit,scale=scale,axis=alt.Axis(format=fmt,tickCount=5)),
        color=alt.condition(alt.datum.Predicted,alt.value(GREEN),alt.value("#A9BFE3")),
        tooltip=[alt.Tooltip("Category:N"),alt.Tooltip("Score:Q",title=unit,format=".4f"),alt.Tooltip("Predicted:N")])
    zero=alt.Chart(pd.DataFrame({"zero":[0]})).mark_rule(color="#A9B8CC",strokeWidth=1).encode(x="zero:Q")
    return style_chart((bars+zero).properties(height=max(205,23*len(frame))))

def comparison_chart(frame):
    names=frame["Model ID"].tolist()
    data=frame.melt(id_vars=["Model ID"],value_vars=["Validation Macro-F1","Test Macro-F1"],var_name="Measure",value_name="Value")
    chart=alt.Chart(data).mark_bar(cornerRadiusEnd=2).encode(
        y=alt.Y("Model ID:N",sort=names,title=None,axis=alt.Axis(labelLimit=190)),
        yOffset=alt.YOffset("Measure:N",sort=["Validation Macro-F1","Test Macro-F1"]),
        x=alt.X("Value:Q",title="Macro-F1",scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format=".0%")),
        color=alt.Color("Measure:N",title=None,scale=alt.Scale(domain=["Validation Macro-F1","Test Macro-F1"],range=[BLUE,GREEN])),
        tooltip=["Model ID:N","Measure:N",alt.Tooltip("Value:Q",format=".2%")])
    return style_chart(chart.properties(height=max(150,min(950,len(names)*29))))

def per_class_chart(per):
    data=per.melt(id_vars=["label"],value_vars=["precision","recall","f1"],var_name="Measure",value_name="Value")
    order=per["label"].tolist()
    chart=alt.Chart(data).mark_bar(cornerRadiusEnd=2).encode(
        y=alt.Y("label:N",sort=order,title=None,axis=alt.Axis(labelLimit=150)),
        yOffset=alt.YOffset("Measure:N",sort=["precision","recall","f1"]),
        x=alt.X("Value:Q",title=None,scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format=".0%")),
        color=alt.Color("Measure:N",title=None,scale=alt.Scale(domain=["precision","recall","f1"],range=["#A9BFE3",BLUE,GREEN])),
        tooltip=["label:N","Measure:N",alt.Tooltip("Value:Q",format=".2%")])
    return style_chart(chart.properties(height=31*len(order)))

def confusion_chart(cm):
    labels=cm["actual_label"].tolist()
    data=cm.melt(id_vars="actual_label",var_name="Predicted",value_name="Count")
    chart=alt.Chart(data).mark_rect(stroke="white",strokeWidth=1).encode(
        x=alt.X("Predicted:N",sort=labels,title="Predicted category",axis=alt.Axis(labelAngle=-40,labelLimit=90)),
        y=alt.Y("actual_label:N",sort=labels,title="Actual category",axis=alt.Axis(labelLimit=110)),
        color=alt.Color("Count:Q",scale=alt.Scale(range=["#F4F7FC",BLUE]),legend=alt.Legend(orient="right"),title="Articles"),
        tooltip=[alt.Tooltip("actual_label:N",title="Actual"),"Predicted:N",alt.Tooltip("Count:Q",format=",d")])
    return style_chart(chart.properties(height=350))
