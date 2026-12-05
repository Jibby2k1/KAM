"""Train a plain causal byte count reference on the same sampled text."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

SEEDS=(881431,881449,881461)
N=16384
ALPHA=(1,4,16,64)


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def packs(rows):
    x=rows[:,:-1].astype("uint64")
    y=rows[:,1:].astype("uint64")
    ctx=x
    for n in range(1,6):
        if n>1:
            ctx=ctx[:,:-1]*256+x[:,n-1:]
        yield ctx,ctx*256+y[:,n-1:]


def tables(rows):
    unigram=(np.bincount(rows[:,1:].ravel(),minlength=256)+1).astype(float)
    fitted=[]
    for k,ky in packs(rows):
        previous=np.unique(k.ravel(),return_counts=True)
        pair=np.unique(ky.ravel(),return_counts=True)
        fitted.append((previous,pair))
    return unigram/unigram.sum(),fitted


def lookup(table,query):
    keys,value=table
    idx=np.minimum(np.searchsorted(keys,query),len(keys)-1)
    return np.where(keys[idx]==query,value[idx],0)


def costs(rows,prior,fitted,alphas):
    base=prior[rows[:,1:]]
    probs=np.stack([base]*len(alphas))
    alphas=np.asarray(alphas)[:,None,None]
    for n,((k,ky),(t,ty)) in enumerate(zip(packs(rows),fitted,strict=True)):
        totals=lookup(t,k)
        hit=lookup(ty,ky)
        probs[:,:,n:]=(hit+alphas*probs[:,:,n:])/(totals+alphas)
    return -np.log(probs)


def checked(tape,role,lock):
    path=tape/f"{role}-bytes.npy"
    assert file_sha(path)==lock[role]["byte_array_sha256"]
    return np.load(path,allow_pickle=False)


def write(path,value):
    with path.open("x") as f:
        json.dump(value,f,indent=2,allow_nan=False,sort_keys=True)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","held"))
    p.add_argument("tape",type=Path)
    p.add_argument("panel",type=Path)
    p.add_argument("seal",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a=p.parse_args()
    lock=json.loads((a.tape/"tape.safe.json").read_text())
    order=np.random.default_rng(a.seed+17429).permutation(lock["train"]["windows"])[:N]
    digest=sha256(order.astype("<u4").tobytes()).hexdigest()
    base,tables_fit=tables(checked(a.tape,"train",lock)[order])
    if a.mode=="fit":
        valid=checked(a.tape,"validation",lock)
        losses=costs(valid,base,tables_fit,ALPHA).mean(axis=(1,2))
        fit=dict(seed=a.seed,losses=dict(zip(ALPHA,losses.tolist(),strict=True)),
                 alpha=ALPHA[int(losses.argmin())],order=digest,trained_targets=N*128,
                 active_contexts=[len(c[0]) for c,_ in tables_fit])
        write(a.output,fit)
    else:
        fit=json.loads(a.seal.read_text())
        assert fit["seed"]==a.seed and fit["order"]==digest
        meta=json.loads((a.panel/"panel.safe.json").read_text())
        assert file_sha(a.panel/"rows.npy")==meta["files"]["rows.npy"]
        data={"wiki":checked(a.tape,"test",lock), "pg19":np.load(a.panel/"rows.npy",allow_pickle=False)}
        out=dict(fit=fit,loss={name:float(costs(x,base,tables_fit,[fit["alpha"]]).mean()) for name,x in data.items()})
        write(a.output,out)
