"""Download L3Cube-IndicNews Hindi full articles, clean them, make leak-free splits.
Source: https://github.com/l3cube-pune/indic-nlp (verify dataset-specific terms before use)
Needs: git, pandas, scikit-learn
"""
import re, subprocess, unicodedata, zipfile
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

if not Path("indic-nlp").exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/l3cube-pune/indic-nlp.git"], check=True)
base = Path("indic-nlp/L3Cube-IndicNews/Hindi/LDC")

def read(split):
    path = base / f"Hindi_LDC_{split}.csv"
    if path.exists():
        return pd.read_csv(path)
    with zipfile.ZipFile(f"{path}.zip") as z:
        name = next(n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n)
        return pd.read_csv(z.open(name))

df = pd.concat([read(s) for s in ("Train", "Valid", "Test")], ignore_index=True)
df = df.rename(columns={"label": "labels", "category": "labels"})[["text", "labels"]]
Path("data").mkdir(exist_ok=True)
df.to_csv("data/raw.csv", index=False)
print("raw rows:", len(df))

df = df.dropna()
df["text"] = df.text.map(lambda s: re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s))).strip())
df = df[df.text != ""]
conflicts = df.groupby("text").labels.nunique()
df = df[~df.text.isin(conflicts[conflicts > 1].index)].drop_duplicates("text")
df = df[~df.text.str[:200].duplicated()]          # same opening = near-duplicate
print("clean rows:", len(df))
print(df.labels.value_counts())

train, rest = train_test_split(df, test_size=0.30, stratify=df.labels, random_state=42)
val, test = train_test_split(rest, test_size=0.50, stratify=rest.labels, random_state=42)
for name, part in (("train", train), ("val", val), ("test", test)):
    part.to_csv(f"data/{name}.csv", index=False)
    print(name, len(part))
