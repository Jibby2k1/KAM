"""On opened panels, pair native and shifted predictions by the same target."""
import argparse
from pathlib import Path

import numpy as np

from held import make_conditional,rank,snapshot
from native_tape import sha,write
from signed import SEEDS,event_prob,load,policy,read

STRATA=("both_hit","lost_hit","gained_hit","neither")
COLUMNS=("targets","nll_change","membership_change","conditional_change",
         "clean_nll","shifted_nll")


def logs(data,fit,prior):
    weights,gate=rank(data,prior)
    hit,cond,_=make_conditional(data,weights,gate)
    p=policy(data,fit["model"],"affine",fit["scales"]["0.15"]["scale"],.15)
    return hit,-np.log(event_prob(p,hit)),-np.log(cond)


def matched(features,run,prior,out):
    lock=read(run/"SEAL.json")
    earlier=prior/"run"/"SEAL.json"
    assert sha(earlier)==lock["prior"]
    feature_file=features/"held-features.json"
    assert sha(feature_file)==lock["features"]
    reports={}
    for role in ("wiki","crec"):
        raw,shift=map(lambda k:load(features,feature_file,f"{role}-{k}"),("clean","shift"))
        assert np.array_equal(raw["p"],shift["p"]) and np.array_equal(raw["docs"],shift["docs"])
        assert np.array_equal(raw["valid"],shift["valid"]) and np.array_equal(raw["far"],shift["far"])
        assert np.array_equal(raw["values"][~raw["far"]],shift["values"][~shift["far"]])
        docs=np.unique(raw["docs"])
        values=[]
        for seed in SEEDS:
            prior_row=snapshot(prior,read(earlier),seed,"preserve")
            fit_file=run/f"fit-{seed}.json"
            assert sha(fit_file)==lock["fit"][fit_file.name]
            fit=read(fit_file)["models"]["affine"]
            hit,ml,cl=logs(raw,fit,prior_row)
            s_hit,sm,sc=logs(shift,fit,prior_row)
            dt=sm+sc-(ml+cl)
            classes=(hit&s_hit,hit&~s_hit,~hit&s_hit,~hit&~s_hit)
            ready=np.column_stack((np.ones(len(hit)),dt,sm-ml,sc-cl,ml+cl,sm+sc))
            one=[]
            for doc in docs:
                available=raw["docs"]==doc
                one.append(np.stack([ready[available&c].sum(0) for c in classes]))
            values.append(np.asarray(one))
        cells=np.array(values)
        merged=cells.mean(0)
        rng=np.random.default_rng(523739)
        indices=rng.integers(len(docs),size=(20000,len(docs)))
        seen=merged[indices].sum(1)
        N=merged[:,:,0].sum()
        panel={}
        for i,cat in enumerate(STRATA):
            group=merged[:,i].sum(0)
            zz=seen[:,i]
            n=zz[:,0]>0
            panel[cat]=dict(targets=int(group[0]),share=float(group[0]/N),
                means={name:float(group[k]/group[0]) for k,name in enumerate(COLUMNS) if k},
                contribution=float(group[1]/N),
                contribution_ci=np.quantile(zz[:,1]/seen[:,:,0].sum(1),[.025,.975]).tolist(),
                change_ci=np.quantile(zz[n,1]/zz[n,0],[.025,.975]).tolist())
        reports[role]=dict(documents=len(docs),targets=int(N),categories=panel)
    write(out,dict(seal=sha(run/"SEAL.json"),opened_diagnostic=True,results=reports))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("features","run","prior","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    matched(a.features,a.run,a.prior,a.out)
