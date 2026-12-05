"""Fixed-suffix byte counts plus a causal cache of older words."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from count_model import count_model, data, likelihood

WORD=re.compile(rb"[A-Za-z]+")
TAIL=re.compile(rb"[A-Za-z]+$")
GRID=(0.,.0625,.125,.25,.5)


def continuation(prefix):
    tail=TAIL.search(prefix)
    partial=tail[0] if tail else b""
    cut=len(prefix)-len(partial)-17
    choices=set()
    for m in WORD.finditer(prefix):
        if m.start()>0 and m.end() <= cut and 5 <= len(m[0]) <= 12:
            w=m[0]
            for item in (w,w.lower(),w.capitalize()):
                if len(item)>len(partial) and item.startswith(partial):
                    choices.add(item)
    return Counter(v[len(partial)] for v in choices)


def cache(rows,lengths):
    values=[]
    flags=[]
    for row,n in zip(rows,lengths,strict=True):
        seq=row.tobytes()
        for k in range(len(seq)-int(n),len(seq)):
            counts=continuation(seq[:k])
            size=sum(counts.values())
            flags.append(bool(size))
            values.append(counts[seq[k]]/size if size else 0.)
    return np.array(values),np.array(flags,dtype=bool)


def wire(folder,role,seal):
    manifest=json.loads((folder/"cue.safe.json").read_text())
    assert manifest["roles"][role]["capacity_passed"] and manifest["tape_sha256"]==seal
    p=folder/f"{role}.npz"
    assert sha256(p.read_bytes()).hexdigest()==manifest["roles"][role]["wire_sha256"]
    with np.load(p,allow_pickle=False) as f:
        return {name:f[name] for name in f.files}


def scores(fit,rows,which):
    text=rows[which]
    ln=rows["lengths"].astype(int)
    m=np.arange(text.shape[1]-1)[None,:] >= text.shape[1]-1 - ln[:,None]
    base=np.exp(-list(likelihood(fit,text))[-1][m])
    c,has=cache(text,ln)
    assert len(c)==sum(ln)
    return [(-np.log(np.where(has,(1-g)*base+g*c,base))) for g in GRID],has


def main(tape,old,new,out):
    receipt=(tape/"tape.safe.json").read_bytes()
    seal=sha256(receipt).hexdigest()
    model=count_model(data(tape,"train",json.loads(receipt)))
    val=wire(old,"validation",seal)
    validation,flags=scores(model,val,"clean")
    loss=[float(v.mean()) for v in validation]
    opt=int(np.argmin(loss))
    report={"tape_sha256":seal,"grid":list(GRID),"validation_clean":loss,"selected_weight":GRID[opt],"roles":{}}
    for folder,in_role,label in ((new,"fresh","fresh"),(old,"test","historical")):
        ds=wire(folder,in_role,seal)
        counts=np.repeat(ds["groups"],ds["lengths"])
        ids,inverse=np.unique(counts,return_inverse=True)
        result={"targets_per_article":np.bincount(inverse).tolist(),"views":{}}
        for mode in ("clean","cue","sham"):
            ls,active=scores(model,ds,mode)
            result["views"][mode]={"cache_active_fraction":float(active.mean()),
                "count_nll":float(ls[0].mean()),"cache_nll":float(ls[opt].mean()),
                "sum_per_article":np.bincount(inverse,weights=ls[opt]).tolist()}
        assert len(ids)==len(result["targets_per_article"])
        report["roles"][label]=result
    out.write_text(json.dumps(report,sort_keys=True,allow_nan=False)+"\n")


def fixture():
    prefix=b" A tiger galloped around the high ground. A wild ti"
    assert continuation(prefix)[ord("g")] > 0
    assert continuation(prefix.replace(b"tiger",b"river"))[ord("g")]==0


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for n in ("tape","historical","fresh","output"):
        p.add_argument(n,type=Path,nargs="?")
    a=p.parse_args()
    fixture()
    if a.tape:
        main(a.tape,a.historical,a.fresh,a.output)
