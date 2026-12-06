"""Causal two-token extension of a fixed subword cache and exact marginal controls."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from cross import GATE, make, reference_checks
from occurrence import Counts, load, weights
from prepare import TARGETS, sha, write

LOCK="76f20282039cf1f58bd134d99d5467ae03ba1717d3e42d51f8b3ec55df713bf8"
BOOKS=("wilde","stoker","dana")
DIFFS={
    "retained_over_baseline":("retained","baseline"),
    "retained_over_independent":("retained","independent"),
    "retained_over_matched_gate":("retained","independent_same_gate"),
    "retained_over_constant":("retained","constant"),
    "pair_phase_over_baseline":("pair_phase","baseline"),
    "baseline_over_native":("baseline","native"),
}


def conditional(weights_,arrival,second_hit):
    matched=(weights_*arrival).sum(axis=-1)
    joint=(weights_*arrival*second_hit).sum(axis=-1)
    keep=np.divide(joint,matched,out=np.zeros_like(joint),where=matched>0)
    marginal=(weights_*second_hit).sum(axis=-1)
    return matched,joint,keep,marginal


def read(root,previous,counts,coef,name="dev"):
    capture=json.loads((root/"source-receipt.json").read_text())
    if name=="dev":
        base=previous
        record=capture["dev"]
        base_hash=record["base_sha256"]
    else:
        base=root
        record=capture["sources"][name]
        base_hash=record["sha256"]
    aux=root/f"{name}-second.npz"
    if sha(base/f"{name}.npz")!=base_hash or sha(aux)!=record["successor_sha256"]:
        raise ValueError("successor tape or original candidate tape changed")
    second=load(root,f"{name}-second")["second"]
    f=make(base,name,counts,coef)
    if second.shape!=f["p"].shape:
        raise ValueError("successor shape mismatch")
    native=f["base"]["decoder"]
    present=f["p"].any(axis=-1)
    W=weights(f["offset"],f["p"])
    regular=np.where(present,(1-GATE)*native+GATE*f["fixed_hit"],native)
    cur=np.flatnonzero(np.arange(len(regular))%TARGETS)
    prev=cur-1
    _,joint,new,ind=conditional(W[prev],f["y"][prev],second[prev]==f["target"][cur,None])
    prev_good=f["fixed_hit"][prev]
    r=GATE*prev_good/regular[prev]
    np.testing.assert_array_equal(prev_good,(W[prev]*f["y"][prev]).sum(axis=-1))
    if np.any(r<0) or np.any(r>=1) or np.any(new<0) or np.any(new>1+2e-14):
        raise ValueError("invalid causal mixture probability")
    active=np.zeros(len(native),bool)
    active[cur]=prev_good>0
    ratio=np.zeros_like(regular)
    ratio[cur]=r
    coupled=np.zeros_like(regular)
    coupled[cur]=new
    independent=np.zeros_like(regular)
    independent[cur]=ind
    pair=np.arange(len(regular))%2==1
    panels={"all":np.ones(len(native),bool),"supported_previous":active,"unsupported_previous":~active,
            "joint_target_available":np.zeros_like(active),"cross_record_only":np.zeros_like(active)}
    panels["joint_target_available"][cur]=joint>0
    panels["cross_record_only"][cur]=(prev_good>0)&(ind>0)&(joint==0)
    entropy=-np.log(prev_good[prev_good>0])
    return {"baseline":regular,"native":native,"current":cur,"posterior":ratio,"retained":coupled,
            "independent":independent,"pair":pair,"active":active,"panels":panels,"groups":f["group"],
            "record_update_kl":entropy}


def mixed(base,branch,g):
    return (1-g)*base+g*branch


def calibrate_one(base,branch,slot):
    def score(a):
        probability=mixed(base,branch,a*slot)
        return float("inf") if np.any(probability<=0) else float(-np.log(probability).mean())
    opt=minimize_scalar(score,bounds=(0.,1.),method="bounded",options={"xatol":1e-12})
    if not opt.success:
        raise ValueError("development scalar calibration failed")
    value=min((0.,float(opt.x),1.),key=score)
    return {"scalar":value,"dev_nll":score(value)}


def fixture():
    W=np.array([[.6,.2,.2],[.4,.6,0.]])
    arrived=np.array([[1,0,1],[0,0,0]],dtype=bool)
    emitted=np.array([[0,1,1],[1,0,0]],dtype=bool)
    r=conditional(W,arrived,emitted)
    np.testing.assert_allclose(r,([.8,0.],[.2,0.],[.25,0.],[.4,.4]),atol=1e-15,rtol=0)
    c=conditional(np.repeat(W/2,2,axis=-1),np.repeat(arrived,2,axis=-1),np.repeat(emitted,2,axis=-1))
    np.testing.assert_allclose(r,c,atol=1e-15,rtol=0)
    # Each slot emits a symbol from {0, 1}. Track the entire two-token
    # joint and test normalization, Bayes conditioning, and both margins.
    spans=np.array([[0,0],[1,1],[0,1]])
    joint=np.zeros((2,2))
    np.add.at(joint,(spans[:,0],spans[:,1]),W[0])
    np.testing.assert_allclose(joint.sum(),1.,atol=1e-15,rtol=0)
    uncoupled=np.outer(joint.sum(1),joint.sum(0))
    for axis in range(2):
        np.testing.assert_allclose(uncoupled.sum(axis),joint.sum(axis),atol=1e-15,rtol=0)
    np.testing.assert_allclose(joint[0,1]/joint.sum(1)[0],r[2][0],atol=1e-15,rtol=0)
    np.testing.assert_allclose(mixed(np.array([.2,.8]),joint[0]/.8,.35).sum(),1.,atol=1e-15,rtol=0)
    return {"cloned_records":True,"matched_marginals":True,"normalized":True,"zero_first_support":True}


def calibrate(root,previous):
    if sha(root/"PROTOCOL.md")!=LOCK:
        raise ValueError("preregistered protocol changed")
    data=read(root,previous,Counts(load(previous,"count-train")),reference_checks(previous))
    b,p,z,q=data["baseline"],data["posterior"],data["retained"],data["independent"]
    result={"protocol":LOCK,"sources":sha(root/"source-receipt.json"),
            "prior_score":sha(previous/"frozen-summary.json"),"prior_frozen_dev":sha(previous/"frozen-dev.json"),
            "gate":GATE,"targets":len(b),"fixtures":fixture(),
            "fits":{"retained":calibrate_one(b,z,p),"independent":calibrate_one(b,q,p),
                    "constant":calibrate_one(b,z,data["active"]),
                    "pair_phase":calibrate_one(b,z,p*data["pair"])},
            "baseline_dev_nll":float(-np.log(b).mean())}
    write(root/"fit-seal.json",result)


def tally(m,change,group):
    units,ids=np.unique(group[m],return_inverse=True)
    if not len(units):
        return {"targets":0,"chapters":0}
    count=np.bincount(ids)
    total=np.bincount(ids,weights=change[m])
    draw=np.random.default_rng(77355).integers(0,len(count),size=(6000,len(count)))
    boot=total[draw].sum(axis=1)/count[draw].sum(axis=1)
    return {"gain":float(total.sum()/count.sum()),"targets":int(count.sum()),"chapters":len(units),
            "ci95":np.quantile(boot,[.025,.975]).tolist()}


def predict(root,previous,domains_to_score=BOOKS):
    lock=json.loads((root/"fit-seal.json").read_text())
    if lock["protocol"]!=LOCK or sha(root/"PROTOCOL.md")!=LOCK or lock["sources"]!=sha(root/"source-receipt.json"):
        raise ValueError("source or protocol differs from scalar fit")
    if lock["prior_score"]!=sha(previous/"frozen-summary.json") or lock["prior_frozen_dev"]!=sha(previous/"frozen-dev.json"):
        raise ValueError("fixed comparator or validation predictor changed")
    count=Counts(load(previous,"count-train"))
    coef=reference_checks(previous)
    scales={k:v["scalar"] for k,v in lock["fits"].items()}
    domains={}
    for name in domains_to_score:
        data=read(root,previous,count,coef,name)
        b,p,z,q=data["baseline"],data["posterior"],data["retained"],data["independent"]
        u=data["active"]
        full={"baseline":b,"native":data["native"],
              "retained":mixed(b,z,scales["retained"]*p),
              "independent":mixed(b,q,scales["independent"]*p),
              "independent_same_gate":mixed(b,q,scales["retained"]*p),
              "constant":mixed(b,z,scales["constant"]*u),
              "pair_phase":mixed(b,z,scales["pair_phase"]*p*data["pair"])}
        for n,a in full.items():
            if n!="native":
                np.testing.assert_array_equal(a[~u],b[~u])
        loss={n:-np.log(a) for n,a in full.items()}
        gr=data["groups"]
        records={}
        for panel,mask in data["panels"].items():
            rs={k:tally(mask,loss[ref]-loss[new],gr) for k,(new,ref) in DIFFS.items()}
            records[panel]={"targets":int(mask.sum()),"chapters":len(np.unique(gr[mask])),"contrasts":rs,
                            "nll":{n:float(l[mask].mean()) if mask.any() else None for n,l in loss.items()}}
        domains[name]={"panels":records,
                       "perplexity":{n:float(np.exp(l.mean())) for n,l in loss.items()},
                       "frozen_prediction_receipt":sha(root/f"frozen-{name}.json"),
                       "state":{"active_previous_targets":int(u.sum()),
                                "posterior_quantiles_when_active":np.quantile(p[u],[.1,.5,.9]).tolist(),
                                "match_kl_nats":float(data["record_update_kl"].mean()),
                                "mean_resumed_mixture_mass":float(scales["retained"]*p.mean())}}
    ok=all(q["panels"]["all"]["contrasts"][name]["gain"]>=bar
           and q["panels"]["all"]["contrasts"][name]["ci95"][0]>0
           for q in domains.values() for name,bar in (("retained_over_baseline",.001),("retained_over_independent",.0005)))
    write(root/"summary.json",{"fit_seal":sha(root/"fit-seal.json"),"domains":domains,
                              "structural_advance":ok,"scalars":scales})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("calibrate","score"))
    p.add_argument("root",type=Path)
    p.add_argument("previous",type=Path)
    a=p.parse_args()
    if a.mode=="calibrate":
        calibrate(a.root,a.previous)
    else:
        predict(a.root,a.previous)
