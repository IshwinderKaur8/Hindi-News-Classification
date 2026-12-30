"""Deterministic complete prefix-filter search for Jaccard on hashed word trigrams.

No probabilistic LSH recall, no arbitrary candidate cap. Very common prefixes may
be expensive. Hash collisions are theoretically possible (64-bit BLAKE2b).
"""
from collections import defaultdict
from decimal import Decimal, ROUND_CEILING
import hashlib
import math
import numpy as np

def shingle_hashes(text,k=3):
    words=text.split()
    if len(words)<k: return np.empty(0,dtype=np.uint64)
    hashes={int.from_bytes(hashlib.blake2b(" ".join(words[i:i+k]).encode("utf-8"),digest_size=8).digest(),"little")
            for i in range(len(words)-k+1)}
    return np.array(sorted(hashes),dtype=np.uint64)

def prefix_length(n, threshold):
    return n-int((Decimal(str(threshold))*n).to_integral_value(rounding=ROUND_CEILING))+1

def jaccard(a,b):
    if not len(a) or not len(b): return 0.0
    common=len(np.intersect1d(a,b,assume_unique=True))
    return common/(len(a)+len(b)-common)

def find_pairs(shingles,threshold=0.85,progress=None):
    if not 0<threshold<=1: raise ValueError("threshold must be in (0,1]")
    sizes=np.array([len(x) for x in shingles],dtype=np.int64)
    nonempty=np.flatnonzero(sizes)
    # Store compact postings as two sorted arrays, not millions of Python lists.
    lengths=np.array([prefix_length(int(sizes[i]),threshold) for i in nonempty],dtype=np.int64)
    if not len(nonempty): return [],0
    # Approximate corpus rarity using fixed hash buckets solely for global ordering.
    # A shared deterministic order preserves prefix-filter completeness; bucket
    # collisions only affect speed, not which Jaccard matches are returned.
    mask=np.uint64((1<<20)-1)
    counts=np.zeros(1<<20,dtype=np.int64)
    for i in nonempty:
        np.add.at(counts,(shingles[i]&mask).astype(np.int64),1)
    prefixes=[]
    for i,n in zip(nonempty,lengths):
        a=shingles[i]
        rarity=counts[(a&mask).astype(np.int64)]
        prefixes.append(a[np.argsort(rarity,kind="stable")[:n]])
    keys=np.concatenate(prefixes)
    owners=np.repeat(nonempty.astype(np.int32),lengths)
    order=np.argsort(keys,kind="stable")
    keys, owners=keys[order], owners[order]
    del order
    pairs=[]
    verified=0
    for i,prefix in zip(nonempty,prefixes):
        left=np.searchsorted(keys,prefix,side="left")
        right=np.searchsorted(keys,prefix,side="right")
        chunks=[owners[a:b] for a,b in zip(left,right) if b>a]
        candidates=np.unique(np.concatenate(chunks))
        candidates=candidates[(candidates>i)&(sizes[candidates]>=threshold*sizes[i]-1e-9)&(sizes[i]>=threshold*sizes[candidates]-1e-9)]
        for j in candidates:
            verified+=1
            score=jaccard(shingles[i],shingles[j])
            if score>=threshold-1e-12: pairs.append((int(i),int(j),score))
        if progress and int(i)%2000==0: progress(int(i),len(shingles),verified)
    return pairs,verified

class Components:
    def __init__(self,n):
        self.parent=list(range(n))
        self.size=[1]*n
    def find(self,x):
        while self.parent[x]!=x:
            self.parent[x]=self.parent[self.parent[x]]
            x=self.parent[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b: return
        if self.size[a]<self.size[b]: a,b=b,a
        self.parent[b]=a
        self.size[a]+=self.size[b]
    def groups(self):
        out=defaultdict(list)
        for i in range(len(self.parent)): out[self.find(i)].append(i)
        return list(out.values())

def plan_retention(records,pairs):
    """Keep one per same-label connected component; quarantine cross-label groups."""
    groups=Components(len(records))
    exact={}
    for i,r in enumerate(records):
        if not r["text"]: continue
        if r["text"] in exact: groups.union(i,exact[r["text"]])
        else: exact[r["text"]]=i
    for i,j,_ in pairs: groups.union(i,j)
    priority={"test":0,"val":1,"train":2}
    decisions={}
    for members in groups.groups():
        if not records[members[0]]["text"]:
            for i in members: decisions[i]=("quarantine_empty",None)
        elif len({records[i]["labels"] for i in members})>1:
            for i in members: decisions[i]=("quarantine_conflicting_component",None)
        else:
            keep=min(members,key=lambda i:(priority[records[i]["partition"]],records[i]["article_id"]))
            for i in members:
                decisions[i]=("keep" if i==keep else "remove_duplicate_component",keep)
    return decisions,groups.groups()
