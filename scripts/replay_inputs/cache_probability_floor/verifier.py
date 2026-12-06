"""Fit and calibrate matched verifiers without opening either held source."""
import argparse
from pathlib import Path

import numpy as np

from guard import prepare,proposal,verify_vote
from held import snapshot
from native_tape import sha,write
from signed import SEEDS,read,sigmoid

STRENGTH=(0.,.125,.25,.5,1.,1.5,2.)
MODES=("query","source")


def load(where,role,condition):
    manifest=where/f"{role}-features.json"
    meta=read(manifest)["roles"][condition]
    path=where/meta.get("path",f"{condition}.npz")
    assert sha(path)==meta["file"]
    with np.load(path,allow_pickle=False) as d:
        return {key:d[key] for key in d.files}


def select_pairs(clean,edit,use):
    valid=clean["source_ok"] & edit["source_ok"] & (clean["values"]!=edit["values"])
    eligible=valid & use[:,None]
    # One pair per target per edit type to prevent a repeated slot from
    # dominating a whole document. The selection uses no query target.
    slots=np.arange(valid.shape[1])[None,:]
    start=np.arange(len(valid))[:,None]%valid.shape[1]
    tie=(slots-start)%valid.shape[1]
    order=np.where(eligible,tie,9999)
    queries=np.flatnonzero(eligible.any(1))
    picked=order[queries].argmin(1)
    a=clean["verify"][queries,picked]
    b=edit["verify"][queries,picked]
    return a-b


def pair_fit(x,n):
    w=np.zeros(n)
    x=x[:,:n].astype(float)
    ridge=.005
    for _ in range(40):
        z=x@w
        p=sigmoid(z)
        obj=np.logaddexp(0,-z).mean()+ridge*np.dot(w,w)/2
        grad=x.T@(p-1)/len(x)+ridge*w
        if np.abs(grad).max()<1e-8:
            break
        H=x.T@(x*(p*(1-p))[:,None])/len(x)+ridge*np.eye(n)
        update=np.linalg.solve(H,grad)
        for k in range(20):
            new=w-update*(.5**k)
            val=np.logaddexp(0,-x@new).mean()+ridge*np.dot(new,new)/2
            if val<=obj:
                w=new
                break
        else:
            raise ValueError("nonconvergent verifier")
    return w


def fit(root,previous,out,seed):
    a=load(root,"dev","fit-0")
    docs=np.unique(a["docs"])
    assert len(docs)==40
    sel=np.random.default_rng(seed).choice(docs,32,replace=False)
    use=np.isin(a["docs"],sel)
    x=np.concatenate([select_pairs(a,load(root,"dev",f"fit-{k}"),use) for k in (1,2)])
    del a
    ca=[load(root,"dev",f"cal-{k}") for k in (0,1)]
    assert len(np.unique(ca[0]["docs"]))==20 and not np.any(np.isin(ca[0]["docs"],sel))
    manifest=previous/"run"/"SEAL.json"
    older=read(manifest)
    old,free=[snapshot(previous,older,seed,m) for m in ("preserve","free")]
    controls=[prepare(b,old,free) for b in ca]
    blocks={}
    for mode,n in zip(MODES,(4,6),strict=True):
        coef=pair_fit(x,n)
        val=[float(np.mean([(-np.log(proposal(b,verify_vote(b,w,coef,s),g,q))).mean()
                           for b,(w,g,q) in zip(ca,controls,strict=True)])) for s in STRENGTH]
        best=int(np.argmin(val))
        blocks[mode]=dict(coefficients=coef.tolist(),selected=STRENGTH[best],cal_nll=val)
    write(out/f"fit-{seed}.json",dict(controllers=blocks,pairs=len(x),articles=32,
          prior=sha(manifest),features=sha(root/"dev-features.json"),seed=seed))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("features","prior","out"):
        p.add_argument(name,type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    a.out.mkdir(mode=0o700,exist_ok=True)
    fit(a.features,a.prior,a.out,a.seed)
