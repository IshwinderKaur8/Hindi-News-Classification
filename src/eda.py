"""EDA of the frozen snapshot. Linguistic exploration is training-only."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import os
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont, features

def save_plot(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)

def find_hindi_font(explicit=None):
    candidates=[explicit,os.environ.get("HINDI_FONT"),
        Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"Nirmala.ttf",
        Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"mangal.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.otf"]
    return next((Path(p) for p in candidates if p and Path(p).is_file()),None)

def hindi_cloud(freq,path,font_path,seed=42):
    """Frequency-scaled word cloud, using Pillow RAQM for Indic text shaping."""
    if not features.check_feature("raqm"):
        raise RuntimeError("Pillow lacks RAQM (required for Hindi shaping)")
    img=Image.new("RGB",(1400,850),"white")
    draw=ImageDraw.Draw(img)
    rng=random.Random(seed)
    occupancy=[]
    colors=["#16566e","#245a90","#307f74","#8d5841","#3a446e"]
    total=max(freq.values(),default=1)
    placed=0
    for word,n in freq.most_common(55):
        initial=max(25,int(100*(n/total)**0.55))
        for size in range(initial,17,-5):
            font=ImageFont.truetype(str(font_path),size,layout_engine=ImageFont.Layout.RAQM)
            l,t,r,b=draw.textbbox((0,0),word,font=font)
            w,h=r-l,b-t
            if w<=0 or h<=0 or w+12>=1400 or h+12>=850: continue
            for _ in range(180):
                x=rng.randint(8,1400-w-8)
                y=rng.randint(8,850-h-8)
                rect=(x-4,y-4,x+w+4,y+h+4)
                if any(rect[0]<q[2] and rect[2]>q[0] and rect[1]<q[3] and rect[3]>q[1] for q in occupancy): continue
                draw.text((x-l,y-t),word,font=font,fill=colors[placed%len(colors)])
                occupancy.append(rect)
                placed+=1
                break
            else: continue
            break
    if not placed: raise RuntimeError("No words could be placed")
    img.save(path)
    return placed

def summary_stats(series):
    return {str(k):float(v) for k,v in series.describe().items() if pd.notna(v)}

def generate_eda(records, decisions, training_stats, sentences, frequencies, original_counts, raw_counts, plots, metrics, font=None):
    plots,metrics=Path(plots),Path(metrics)
    plots.mkdir(parents=True,exist_ok=True); metrics.mkdir(parents=True,exist_ok=True)
    sns.set_theme(style="whitegrid",palette="deep")
    df=pd.DataFrame(training_stats)
    df.to_csv(metrics/"training_article_statistics.csv",index=False)
    retained=Counter(r["labels"] for i,r in enumerate(records) if decisions[i][0]=="keep")
    cats=sorted(set(original_counts)|set(raw_counts))
    dist=pd.DataFrame({"raw":[raw_counts.get(c,0) for c in cats],
        "phase2":[original_counts.get(c,0) for c in cats],"phase3":[retained.get(c,0) for c in cats]},index=cats)
    dist.to_csv(metrics/"class_distribution.csv",index_label="label")
    fig,ax=plt.subplots(figsize=(12,6))
    dist.plot.barh(ax=ax); ax.set(xlabel="Articles",ylabel="Category",title="Raw vs. Phase 2 vs. Phase 3 class distribution")
    save_plot(fig,plots/"01_class_distribution.png")
    fig,ax=plt.subplots(figsize=(10,5))
    split_counts=pd.crosstab(pd.Series([r["labels"] for i,r in enumerate(records) if decisions[i][0]=="keep"],name="category"),
                            pd.Series([r["partition"] for i,r in enumerate(records) if decisions[i][0]=="keep"],name="partition"))
    split_counts.to_csv(metrics/"final_partition_classes.csv")
    split_counts.reindex(columns=["train","val","test"],fill_value=0).plot.barh(ax=ax)
    ax.set(xlabel="Articles",title="Final stratified partition coverage")
    save_plot(fig,plots/"02_partition_distribution.png")
    fig,ax=plt.subplots(figsize=(9,5))
    ax.hist(df["original_word_count"],bins=60,alpha=.6,label="Before cleaning")
    ax.hist(df["word_count"],bins=60,alpha=.6,label="After cleaning")
    ax.set(xlabel="Words per training article",ylabel="Articles",title="Training article length"); ax.legend()
    save_plot(fig,plots/"03_word_counts.png")
    fig,ax=plt.subplots(figsize=(9,5))
    x=[length for length,count in sorted(sentences.items())]
    y=[sentences[length] for length in x]
    ax.bar(x,y,width=1); ax.set(xlabel="Words per sentence",ylabel="Sentence count",title="Training sentence lengths",yscale="log")
    if x:
        cutoff=x[min(len(x)-1,int(np.searchsorted(np.cumsum(y),.99*sum(y))))]
        ax.set_xlim(0,max(10,cutoff+1)); ax.set_title("Training sentence lengths (display through 99th percentile)")
    save_plot(fig,plots/"04_sentence_lengths.png")
    pd.DataFrame(sorted(sentences.items()),columns=["words","sentences"]).to_csv(metrics/"sentence_length_counts.csv",index=False)
    fig,ax=plt.subplots(figsize=(10,6))
    groups=[df.loc[df.labels==c,"word_count"].tolist() for c in cats if (df.labels==c).any()]
    names=[c for c in cats if (df.labels==c).any()]
    import inspect
    orient = {'orientation':'horizontal'} if 'orientation' in inspect.signature(ax.boxplot).parameters else {'vert':False}
    ax.boxplot(groups,showfliers=False,**orient)
    ax.set_yticks(range(1,len(names)+1),names)
    ax.set(xlabel="Words",title="Training article length by category (outliers hidden)")
    save_plot(fig,plots/"05_category_lengths.png")
    fig,ax=plt.subplots(figsize=(9,5))
    ax.hist(df["devanagari_share"],bins=30,alpha=.7,label="Devanagari")
    ax.hist(df["latin_share"],bins=30,alpha=.7,label="Latin")
    ax.set(xlabel="Fraction of letter characters",ylabel="Training articles",title="Script and code-mixing inspection"); ax.legend()
    save_plot(fig,plots/"06_script_distribution.png")
    word_rows=[]
    overall=Counter()
    for label,counts in frequencies.items():
        overall.update(counts)
        for word,count in counts.most_common(30): word_rows.append({"label":label,"word":word,"count":count})
    for word,count in overall.most_common(50): word_rows.append({"label":"ALL_TRAIN","word":word,"count":count})
    pd.DataFrame(word_rows,columns=["label","word","count"]).to_csv(metrics/"frequent_words.csv",index=False,encoding="utf-8-sig")
    # Ranked counts avoid broken Devanagari shaping in default Matplotlib fonts.
    fig,ax=plt.subplots(figsize=(9,5))
    top=overall.most_common(20)
    ax.bar(range(1,len(top)+1),[v for _,v in top]); ax.set(xlabel="Word rank (see frequent_words.csv)",ylabel="Occurrences",title="Most frequent Hindi words, stopwords excluded")
    save_plot(fig,plots/"07_frequent_words.png")
    font_path=find_hindi_font(font)
    warnings=[]
    clouds={}
    if font_path and features.check_feature("raqm"):
        for label,freq in [("all_train",overall),*sorted(frequencies.items())]:
            if not freq: continue
            try: clouds[label]=hindi_cloud(freq,plots/f"wordcloud_{label}.png",font_path)
            except (RuntimeError,OSError) as exc: warnings.append(f"{label}: {exc}")
    else:
        warnings.append("Hindi word clouds unavailable: supply a Devanagari font via --font and a Pillow build with RAQM.")
    report={"training_articles":len(df),"training_word_count":summary_stats(df.word_count),
            "original_training_whitespace_word_count":summary_stats(df.original_word_count),
            "sentence_count":int(sum(sentences.values())),"training_vocabulary_after_stopwords":len(overall),
            "training_non_devanagari_articles":int(df.devanagari_share.eq(0).sum()),
            "mean_devanagari_letter_share":float(df.devanagari_share.mean()),
            "mean_latin_letter_share":float(df.latin_share.mean()),
            "wordcloud_generated_words":clouds,"hindi_font":str(font_path) if font_path else None,
            "warnings":warnings,"eda_scope":"Language statistics from retained Phase 3 training articles only; class counts include all partitions."}
    return report
