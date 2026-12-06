"""Replay document-paired likelihood, matched classification and the fixed verifier gate."""
import argparse
from pathlib import Path

import numpy as np

from native_tape import sha,write
from signed import SEEDS,read


def means(x,n,r):
    assert n.shape==x.shape and len(x)==3
    if n.sum()==0:
        return None
    boot_n=np.sum(n[:,r],axis=(0,2))
    keep=boot_n>0
    boot_x=np.sum(x[:,r[keep]],axis=(0,2))
    return dict(mean=float(x.sum()/n.sum()),ci=np.quantile(boot_x/boot_n[keep],[.025,.975]).tolist(),
                per_seed=np.divide(x.sum(1),n.sum(1),where=n.sum(1)>0).tolist(),
                targets=int(n[0].sum()),documents=int(np.count_nonzero(n[0])))


def run(where,out):
    seal=where/"SEAL.json"
    committed=read(seal)
    results=[]
    fits={}
    for seed in SEEDS:
        fit=where/f"fit-{seed}.json"
        assert sha(fit)==committed["fits"][fit.name]
        fits[str(seed)]=read(fit)
        row=read(where/f"held-{seed}.json")
        assert row["seed"]==seed and row["seal"]==sha(seal) and row["budget"]==.15
        results.append(row)
    cohorts={}
    for cond in results[0]["conditions"]:
        variants=[a["conditions"][cond] for a in results]
        docs=variants[0]["unverified"]["docs"]
        assert all(r["unverified"]["docs"]==docs for r in variants)
        boot=np.random.default_rng(693991).integers(len(docs),size=(20000,len(docs)))
        raw={}
        scores={}
        pairs={}
        for name in variants[0]:
            v=[x[name] for x in variants]
            raw[name]=np.asarray([a["stats"] for a in v])
            array=raw[name]
            scores[name]={}
            for j,label in enumerate(results[0]["strata"]):
                scores[name][label]={metric:means(array[:,:,j,k],array[:,:,j,0],boot)
                                    for k,metric in enumerate(results[0]["columns"]) if k}
            scores[name]["worst_all_byte"]=max(a["worst_all_byte"] for a in v)
            scores[name]["worst_actual_target"]=max(a["worst_actual_target"] for a in v)
            assert scores[name]["worst_all_byte"]<=.150000001
            interventions=np.array([x["dose"] for x in v])
            scores[name]["value_edit"]=means(interventions[:,:,1],interventions[:,:,0],boot)
            if "classification" in v[0]:
                a=np.array([x["classification"] for x in v])
                pairs[name]=dict(accuracy=means(a[:,:,1],a[:,:,0],boot),
                                 extra_above_chance=means(a[:,:,1]-.5*a[:,:,0],a[:,:,0],boot),
                                 log_loss=means(a[:,:,2],a[:,:,0],boot))
        n=raw["unverified"][...,0]
        assert all(np.array_equal(a[...,0],n) for a in raw.values())
        g={}
        for name in raw:
            x=raw[name]
            g[name]={}
            for j,stratum in enumerate(results[0]["strata"]):
                g[name][stratum]=dict(repair_over_original=means(x[:,:,j,1]-x[:,:,j,2],n[:,:,j],boot),
                                     repair_over_uniform=means(x[:,:,j,3]-x[:,:,j,2],n[:,:,j],boot))
        comparison={}
        if "source" in raw:
            for trial,ref in (("source","unverified"),("source","query"),("query","unverified")):
                diff=raw[ref]-raw[trial]
                comparison[trial+"_over_"+ref]={k:{stratum:means(diff[:,:,j,i],n[:,:,j],boot)
                   for j,stratum in enumerate(results[0]["strata"])}
                   for i,k in enumerate(results[0]["columns"]) if k in ("nll","repair_nll")}
        cohorts[cond]=dict(scores=scores,guard=g,rows=n[0,:,0].sum().item(),
                           paired=comparison,pairs=pairs,
                           dense_checks=sum(r["unverified"].get("dense_checks",0) for r in variants))
    flags={}
    for source in ("book","crec"):
        changed=cohorts[f"fresh/{source}/3"]["paired"]
        native=cohorts[f"fresh/{source}/0"]["paired"]
        raw=changed["source_over_unverified"]["nll"]["all"]
        comparator=changed["source_over_query"]["nll"]["all"]
        flags[source]=dict(alt_gain=raw["mean"]>=.002 and raw["ci"][0]>0,
                           native_noninferiority=native["source_over_unverified"]["nll"]["all"]["mean"]>=-.002,
                           over_query=comparator["mean"]>=.002 and comparator["ci"][0]>0)
    write(out,dict(protocol=sha(seal),fits=fits,cohorts=cohorts,decisions=flags))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.run,a.out)
