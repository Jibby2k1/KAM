"""Score held probability factors, stress conditions and frozen output interventions."""
import argparse
from pathlib import Path

import numpy as np

from native_tape import sha,write
from signed import CAPS,MODES,SEEDS,EPS,event_prob,key,load,policy,read,sigmoid

STRATA=("all","hit","active_miss","far_only","deep","paired_edit")
COLS=("n","nll","membership_nll","conditional_nll","brier","mass","observed",
      "cut","sham","restored")
INIT=np.log(.10/.85)


def snapshot(prior,seal,seed,regime):
    p=prior/"run"/f"fit-{regime}-{seed}.json"
    assert seal["fit"][p.name]==sha(p)
    m=read(p)["modes"]["affine_rank"]
    return m["trace"][str(m["selected"])]


def rank(data,row):
    logits=data["logits"]+data["rank"]@np.asarray(row["rank"])
    logits=np.where(data["valid"],logits,-1e9)
    w=np.exp(logits-logits.max(1,keepdims=True))*data["valid"]
    w/=np.maximum(w.sum(1,keepdims=True),EPS)
    g=.95*sigmoid(INIT+data["gate"][:,:6]@np.asarray(row["beta"]))*data["active"]
    return w,g


def make_conditional(data,weights,gate):
    b=data["support"]
    p=data["p"]
    hit=data["gold"].any(1)
    mass=(weights*data["gold"]).sum(1)
    inner=np.where(hit,p/np.maximum(b,EPS),p/np.maximum(1-b,EPS))
    new=np.where(hit,(1-gate)*inner+gate*mass,inner)
    return hit,new,inner


def interventions(data,w,g,q,old_cond):
    target=data["gold"]
    right=data["far"]&target
    wrong=data["far"]&data["valid"]&~target
    wrong_slot=np.argmax(wrong,axis=1)
    dest=data["values"][np.arange(len(w)),wrong_slot]
    sham_donor=wrong&(data["values"]!=dest[:,None])
    right_total=(w*right).sum(1)
    wrong_total=(w*sham_donor).sum(1)
    dose=np.minimum(right_total,wrong_total)
    pair=dose>0
    hit=target.any(1)
    orig=(1-g)*old_cond+g*(w*target).sum(1)

    def transport(lender,total,restore=False):
        taken=w*lender*(dose/np.maximum(total,1e-25))[:,None]
        kept=((w-taken)*target).sum(1)
        returned=(taken*target).sum(1) if restore else taken.sum(1)*target[np.arange(len(w)),wrong_slot]
        return (1-g)*old_cond+g*(kept+returned)
    cut=transport(right,right_total)
    sham=transport(sham_donor,wrong_total)
    restore=transport(right,right_total,True)
    assert (q[hit]>0).all()
    baseline=np.where(pair,orig,1.)
    effects=[np.log(baseline)-np.log(np.where(pair,z,1.)) for z in (cut,sham,restore)]
    assert np.abs(effects[1]).max()<1e-12 and np.abs(effects[2]).max()<1e-12
    return pair,effects


def strata(data,pair,hit):
    return (np.ones(len(hit),bool),hit,data["active"]&~hit,
            data["far_hit"]&~data["near_hit"],data["depth"]>=4,pair)


def measure(data,q,conditional,hit,pair,effects,budget=None,exact_base=False):
    b=data["support"]
    p=data["p"]
    factor=event_prob(q,hit)
    assert np.all(factor>0) and np.all(conditional>0)
    m=-np.log(factor)
    c=-np.log(conditional)
    total=m+c
    if exact_base:
        np.testing.assert_allclose(total,-np.log(p),atol=6e-10,rtol=0)
        total=-np.log(p)
    if np.array_equal(q,b):
        total=np.where(hit,total,-np.log(p))
    miss_delta=(np.log1p(-b[~hit])-np.log1p(-q[~hit]))
    upper=float(miss_delta.max(initial=0.))
    if budget is not None:
        assert upper<=budget+1e-9
    matrix=np.column_stack((np.ones(len(p)),total,m,np.where(hit,c,0.),
                           (q-hit.astype(float))**2,q,hit,*effects))
    info=[]
    labels=np.unique(data["docs"])
    _,inds=np.unique(data["docs"],return_inverse=True)
    for mask in strata(data,pair,hit):
        info.append(np.stack([np.bincount(inds[mask],weights=mcol[mask],minlength=len(labels))
                              for mcol in matrix.T],axis=1))
    bins={}
    idx=np.minimum((q*10).astype(int),9)
    for name,x in (("n",np.ones(len(q))),("prob",q),("hit",hit.astype(float))):
        bins[name]=np.bincount(idx,weights=x,minlength=10).tolist()
    return dict(groups=np.stack(info,axis=1).tolist(),docs=labels.tolist(),worst_miss=upper,bins=bins)


def score(data,models,prior):
    old,freer=prior
    w,g=rank(data,old)
    wf,gf=rank(data,freer)
    b=data["support"]
    hit,conditional,base_cond=make_conditional(data,w,g)
    pnew=b+gf*(1-b)
    fw_cond=(1-gf)*data["p"]+gf*(wf*data["gold"]).sum(1)
    full_cond=fw_cond/event_prob(pnew,hit)
    pair,effects=interventions(data,w,g,pnew,base_cond)
    result=dict(base=measure(data,b,base_cond,hit,pair,effects,budget=0.,exact_base=True),
                preserve=measure(data,b,conditional,hit,pair,effects,budget=0.),
                positive=measure(data,pnew,conditional,hit,pair,effects),
                prior_free=measure(data,pnew,full_cond,hit,pair,effects))
    for mode in MODES:
        v=models[mode]
        for budget in CAPS:
            k=key(budget)
            q=policy(data,v["model"],mode,v["scales"][k]["scale"],budget)
            result[f"{mode}/{k}"]=measure(data,q,conditional,hit,pair,effects,budget)
    return result


def run(features,parent,out,seed):
    lock=out/"SEAL.json"
    qualified=read(lock)
    f=out/f"fit-{seed}.json"
    assert sha(f)==qualified["fit"][f.name]
    models=read(f)["models"]
    previous_seal=parent/"run"/"SEAL.json"
    assert sha(previous_seal)==qualified["prior"]
    old,free=[snapshot(parent,read(previous_seal),seed,mode) for mode in ("preserve","free")]
    receipt=features/"held-features.json"
    assert sha(receipt)==qualified["features"]
    result={}
    for role in sorted(read(receipt)["roles"]):
        data=load(features,receipt,role)
        result[role]=score(data,models,(old,free))
    write(out/f"held-{seed}.json",dict(seed=seed,fit=sha(f),seal=sha(lock),
                                      result=result,strata=STRATA,cols=COLS))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("features","parent","out"):
        p.add_argument(name,type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    run(a.features,a.parent,a.out,a.seed)
