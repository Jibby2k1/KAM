"""Fit exact causal subword counts on older train sources only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MAX_ORDER=4
BACKOFF=16.
KEY=np.dtype([("context","<u8"),("word","<u2")])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")


def codes(x,order):
    assert x.shape[-1]>=order
    at=np.zeros(x.shape[:-1],np.uint64)
    for k in range(order,0,-1):
        at=(at<<np.uint64(16))|x[..., -k].astype(np.uint64)
    return at


def training_codes(seq,order):
    code=np.zeros(len(seq)-order,np.uint64)
    for k in range(order):
        code=(code<<np.uint64(16))|seq[k:k+len(code)].astype(np.uint64)
    return code


def pair(context,word):
    result=np.empty(context.shape,KEY)
    result["context"]=context
    result["word"]=word
    return result


def tables(docs,capacity):
    unigram=np.full(50257,.5)
    for ids in docs:
        unigram+=np.bincount(ids,minlength=len(unigram))
    tables={}
    for order in range(1,capacity+1):
        count=sum(max(0,len(d)-order) for d in docs)
        packed=np.empty(count,dtype=KEY)
        start=0
        for ids in docs:
            c=training_codes(ids,order)
            end=start+len(c)
            packed[start:end]=pair(c,ids[order:])
            start=end
        keys,freq=np.unique(packed,return_counts=True)
        groups,starts=np.unique(keys["context"],return_index=True)
        tables[order]=(keys,freq,groups,np.add.reduceat(freq,starts))
    return unigram/unigram.sum(),tables


def lookup(keys,counts,wanted):
    k=keys.searchsorted(wanted)
    safe=np.minimum(k,len(keys)-1)
    return np.where((k<len(keys))&(keys[safe]==wanted),counts[safe],0)


def score(model,x,y):
    base,keys=model
    p=base[y].copy()
    out={0:p.copy()}
    for order,(joint,n,context,total) in keys.items():
        suffix=codes(x,order)
        numerator=lookup(joint,n,pair(suffix,y))
        denominator=lookup(context,total,suffix)
        assert (numerator<=denominator).all()
        p=(numerator+BACKOFF*p)/(denominator+BACKOFF)
        out[order]=p.copy()
    return out


def source(work):
    registry=json.loads((work/"count-registry.json").read_text())
    assert sha(work/"count-tape.npz")==registry["tape"]
    assert not set(registry["train"])&set(registry["dev"])
    with np.load(work/"count-tape.npz",allow_pickle=False) as f:
        return {key:f[key] for key in f.files},registry


def choose(work,out):
    docs,registry=source(work)
    model=tables([docs[k] for k in registry["train"]],MAX_ORDER)
    values={i:[] for i in range(MAX_ORDER+1)}
    for key in registry["dev"]:
        a=docs[key]
        indices=np.sort(np.random.default_rng(332590).choice(
            np.arange(MAX_ORDER,len(a)),min(4096,len(a)-MAX_ORDER),replace=False))
        x=a[indices[:,None]+np.arange(-MAX_ORDER,0)]
        probs=score(model,x,a[indices])
        for i,p in probs.items():
            values[i].append(float(-np.log(p).mean()))
    losses={i:float(np.mean(v)) for i,v in values.items()}
    chosen=min(losses,key=losses.get)
    write(out,dict(order=chosen,losses=losses,dev=registry["dev"],
                   registry=sha(work/"count-registry.json"),entries={i:len(v[0]) for i,v in model[1].items()}))


def held(work,out):
    docs,registry=source(work)
    fit=json.loads((work/"COUNT_FIT.json").read_text())
    assert fit["registry"]==sha(work/"count-registry.json")
    model=tables([docs[k] for k in registry["train"]],fit["order"])
    specs=json.loads((work/"sources.json").read_text())["domains"]
    prob={}
    for key,v in specs.items():
        path=work/f"tape-{key}.npz"
        assert sha(path)==v["sha256"]
        with np.load(path,allow_pickle=False) as f:
            prob[key]=score(model,f["x"][:,-MAX_ORDER:],f["y"])[fit["order"]]
    np.savez_compressed(out,**prob)
    write(work/"COUNT_HELD.json",dict(sha256=sha(out),fit=sha(work/"COUNT_FIT.json"),
                                     sources=sha(work/"sources.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","held"))
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    (choose if a.mode=="fit" else held)(a.work,a.out)
