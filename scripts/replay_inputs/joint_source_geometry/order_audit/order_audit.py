"""Compare sorted-byte and ordered conditioning at exactly matched training exposure."""
import argparse
import json
from pathlib import Path

import numpy as np

from native_tape import SPAN, TARGETS, sha, write

WIDTHS = (4, 8, 16)
STRENGTH = (1.,4.,16.,64.,256.)
COMMISSIONS = ("wiki","book","fr")


def read(root, role):
    receipt = json.loads((root/"receipt.json").read_text())
    tape = root/f"{role}.npz"
    assert sha(tape)==receipt["roles"][role]["sha256"]
    with np.load(tape,allow_pickle=False) as d:
        return d["raw"],np.repeat(d["docs"],TARGETS)


def contexts(rows,width):
    shape=np.lib.stride_tricks.sliding_window_view(rows,width,axis=1)
    return shape[:,SPAN-width:SPAN-width+TARGETS].reshape(-1,width)


def pack(x):
    return np.ascontiguousarray(x).view(np.dtype((np.void,x.shape[1]))).reshape(-1)


def lookup(keys, count, query):
    i = np.searchsorted(keys,query)
    j = np.minimum(i,len(keys)-1)
    return np.where((i<len(keys))&(keys[j]==query),count[j],0)


def counts(x,y):
    return (np.unique(pack(x),return_counts=True),
            np.unique(pack(np.column_stack((x,y))),return_counts=True))


def stats(c,x,y):
    key, emission = c
    return lookup(*key,pack(x)),lookup(*emission,pack(np.column_stack((x,y))))


def logprob(total,count,y,prior,strength):
    return np.log(count+strength*prior[y])-np.log(total+strength)


def paired(x,flag,docs,boot):
    _,i=np.unique(docs,return_inverse=True)
    n=np.bincount(i,weights=flag)
    y=np.bincount(i,weights=np.where(flag,x,0.))
    if not n.sum():
        return None
    b=n[boot].sum(1)
    keep=b>0
    return dict(targets=int(n.sum()),documents=int(np.count_nonzero(n)),
                mean=float(y.sum()/n.sum()),ci=np.quantile(y[boot][keep].sum(1)/b[keep],[.025,.975]).tolist())


def run(native,wiki,external,out):
    train,_=read(native,"train")
    validate,_=read(native,"validation")
    texts={r:read(wiki if r=="wiki" else external,r) for r in COMMISSIONS}
    prior=np.bincount(train[:,-TARGETS:].reshape(-1),minlength=256).astype(float)+1
    prior/=prior.sum()
    labels_train=train[:,-TARGETS:].reshape(-1)
    dev=validate[:,-TARGETS:].reshape(-1)
    choices={}
    result={}
    for width in WIDTHS:
        c_train=contexts(train,width)
        c_val=contexts(validate,width)
        fitted=counts(c_train,labels_train),counts(np.sort(c_train,axis=1),labels_train)
        norms=[]
        for x,table in zip((c_val,np.sort(c_val,axis=1)),fitted,strict=True):
            c, y=stats(table,x,dev)
            val=[float(-logprob(c,y,dev,prior,p).mean()) for p in STRENGTH]
            norms.append(dict(strength=STRENGTH[int(np.argmin(val))],validation_nll=val))
        choices[width]=norms
        views={}
        for role,(data,docs) in texts.items():
            ids=np.unique(docs)
            boot=np.random.default_rng(621998).integers(len(ids),size=(20000,len(ids)))
            test=contexts(data,width)
            y=data[:,-TARGETS:].reshape(-1)
            ordered,symmetric=fitted
            co,yo=stats(ordered,test,y)
            cs,ys=stats(symmetric,np.sort(test,axis=1),y)
            swap=np.ascontiguousarray(test[:,::-1])
            cr,yr=stats(ordered,swap,y)
            ca,ya=stats(symmetric,np.sort(swap,axis=1),y)
            np.testing.assert_array_equal((ca,ya),(cs,ys))
            o,s=(r["strength"] for r in norms)
            lo=logprob(co,yo,y,prior,o)
            ls=logprob(cs,ys,y,prior,s)
            lr=logprob(cr,yr,y,prior,o)
            alive=np.ones(len(y),bool)
            match=(co>0)&(cs>0)
            views[role]=dict(n=len(y),documents=len(ids),ordered_coverage=float((co>0).mean()),
                 count_train_rows=len(labels_train),pooled_coverage=float((cs>0).mean()),
                 gain=paired(lo-ls,alive,docs,boot),gain_both=paired(lo-ls,match,docs,boot),
                 nll=dict(ordered=float(-lo.mean()),pooled=float(-ls.mean())),
                 reversed=paired(lo-lr,alive,docs,boot),reversed_both=paired(lo-lr,(co>0)&(cr>0),docs,boot),
                 gold_mass=dict(ordered=paired(np.exp(lo),match,docs,boot),
                                pooled=paired(np.exp(ls),match,docs,boot)))
        result[width]=views
    write(out,dict(choices=choices,results=result,input_receipts=[sha(p/"receipt.json") for p in (native,wiki,external)]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("native","wiki","external","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.native,a.wiki,a.external,a.out)
