"""Hindi-aware deterministic preprocessing (no learned state)."""
import hashlib
import html
import re
import unicodedata as ud
from functools import lru_cache
from importlib.metadata import version
from html.parser import HTMLParser

URL = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.I)
SPACE = re.compile(r"\s+")
SENTENCE = re.compile(r"[।॥.!?！？]+")
NEGATIONS = {"न","नहीं","ना","मत","बिना","नही","नकार","न तो"}
SOURCE = "https://github.com/stopwords-iso/stopwords-hi"

class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts=[]
        self.hidden=0
    def handle_starttag(self, tag, attrs):
        if tag in {"script","style"}: self.hidden+=1
        if not self.hidden: self.parts.append(" ")
    def handle_endtag(self,tag):
        if tag in {"script","style"}: self.hidden=max(0,self.hidden-1)
        if not self.hidden: self.parts.append(" ")
    def handle_data(self,data):
        if not self.hidden: self.parts.append(data)

def visible_text(text):
    value=ud.normalize("NFC",html.unescape(str(text)))
    if "<" in value and re.search(r"</?[a-zA-Z][^>]*>",value):
        parser=VisibleText()
        parser.feed(value)
        parser.close()
        value="".join(parser.parts)
    value=URL.sub(" ",value)
    # Format controls are not lexical tokens; preserve Devanagari combining marks.
    value="".join("" if ch in "\u200c\u200d\ufeff" else " " if ud.category(ch).startswith("C") else ch for ch in value)
    return SPACE.sub(" ",value).strip()

def tokenize(text):
    """Retain letters, numbers and their combining marks across scripts."""
    current=[]
    words=[]
    for ch in ud.normalize("NFC",str(text)).lower():
        cat=ud.category(ch)[0]
        if cat in {"L","N"} or (cat=="M" and current):
            current.append(ch)
        else:
            if current: words.append("".join(current))
            current=[]
    if current: words.append("".join(current))
    return words

def clean_text(text):
    return " ".join(tokenize(visible_text(text)))

def sentence_lengths(text):
    return [len(tokens) for s in SENTENCE.split(visible_text(text)) if (tokens:=tokenize(s))]

@lru_cache(maxsize=1)
def load_stopwords():
    import stopwordsiso
    if not stopwordsiso.has_lang("hi"):
        raise RuntimeError("Hindi list is missing from stopwordsiso")
    words={w for s in stopwordsiso.stopwords("hi") for w in tokenize(s) if len(tokenize(s))==1}
    words-=NEGATIONS
    if not words: raise RuntimeError("Hindi stopword list is empty")
    digest=hashlib.sha256("\n".join(sorted(words)).encode("utf-8")).hexdigest()
    return frozenset(words), {"source":SOURCE,"package":"stopwordsiso","version":version("stopwordsiso"),
                             "effective_word_count":len(words),"sha256":digest,
                             "protected_negations":sorted(NEGATIONS)}

def remove_stopwords(text, words=None):
    if words is None: words=load_stopwords()[0]
    return " ".join(w for w in tokenize(text) if w not in words or w in NEGATIONS)

def script_statistics(text):
    letters=[c for c in text if ud.category(c).startswith("L")]
    devanagari=sum("\u0900"<=c<="\u097f" or "\ua8e0"<=c<="\ua8ff" for c in letters)
    latin=sum("LATIN" in ud.name(c,"") for c in letters)
    return devanagari,latin,len(letters)
