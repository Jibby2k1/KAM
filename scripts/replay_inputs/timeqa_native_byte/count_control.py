"""Matched-exposure suffix counts with smoothing chosen on development only."""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS=(881431,881449,881461)
STRENGTHS=np.array([.5,2.,8.,32.,128.])
WIDTH=128


def contexts(windows,order):
    out=np.zeros((len(windows),WIDTH),dtype=np.uint64)
    for i in range(1,order+1):
        out[:,i-1:]+=windows[:,:WIDTH-i+1].astype(np.uint64)<<(8*(i-1))
    return out.ravel()


def frequency(keys,cts,queries):
    j=np.searchsorted(keys,queries)
    i=np.minimum(j,len(keys)-1)
    return np.where(keys[i]==queries,cts[i],0)


def retrieve(rows,dev,test):
    tapes=[dev,test]
    answer=rows[:,1:].ravel()
    global_counts=np.bincount(answer,minlength=256)
    probs=[np.repeat(((global_counts[w[:,1:].ravel()]+.5)/(global_counts.sum()+128))[:,None],
                     len(STRENGTHS),axis=1) for w in tapes]
    result=[]
    for order in range(1,6):
        training=contexts(rows,order)
        allowed=np.tile(np.arange(WIDTH)+1>=order,len(rows))
        k,counts=np.unique(training[allowed],return_counts=True)
        both,counts_joint=np.unique(training[allowed]*256+answer[allowed],return_counts=True)
        for a,tape in enumerate(tapes):
            context=contexts(tape,order)
            y=tape[:,1:].ravel()
            n=frequency(k,counts,context)[:,None]
            actual=frequency(both,counts_joint,context*256+y)[:,None]
            allowed=np.tile(np.arange(WIDTH)+1>=order,len(tape))
            probs[a][allowed]=((actual+probs[a]*STRENGTHS)/(n+STRENGTHS))[allowed]
        nll=-np.log(probs[0]).mean(axis=0)
        candidate=int(nll.argmin())
        result.append((float(nll[candidate]),order,candidate,-np.log(probs[1][:,candidate])))
    return min(result,key=lambda x:x[:3])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    train,dev,test=(np.load(a.root/f"{s}-tape.npz") for s in ("train","dev","test"))
    windows=train["windows"]
    test_windows=test["windows"]
    result={}
    for seed in SEEDS:
        order=np.random.default_rng(seed+791).permutation(len(windows))[:16384]
        valid,depth,alpha,held=retrieve(windows[order],dev["windows"],test_windows)
        result[str(seed)]={"training_exposures":int(len(order)*WIDTH),
                           "dev_nll":valid,"order":depth,"alpha":float(STRENGTHS[alpha]),
                           "all_nll":float(held.mean()),
                           "conflicting_date_nll":float(held[test["conflict"]].mean())}
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
