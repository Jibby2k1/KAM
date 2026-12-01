#!/usr/bin/env python3
"""Combine stationary and archived forecasts with causal posterior weights."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from kam_math_kl_protocol import write_json
from kam_markov_prequential_readouts import N, predict as baseline
from kam_mixed_capability_acquisition import ROOT, file_hash
from kam_prequential_conditional_reset import interval, reset
from kam_prequential_regime_archive import CAPACITY, THRESHOLD, WINDOW, WIDTH, archive_predict, metrics
from kam_prequential_window_evidence import pins
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-stationary-archive-backoff-v1"
RATES = (0., .0025, .01, .04, .16)
COHORTS = {
    "dev-return": (999011,512,.5,True,0.),
    "dev-novel": (999023,512,.5,False,0.),
    "return": (999029,1024,.5,True,0.),
    "drifting-return": (999043,1024,.30,True,.24),
    "novel": (999067,1024,.5,False,0.),
}
SOURCES = ("scripts/kam_prequential_archive_backoff.py","scripts/kam_prequential_regime_archive.py",
           "scripts/kam_prequential_window_evidence.py","scripts/kam_prequential_conditional_reset.py",
           "scripts/kam_markov_prequential_readouts.py")


def data(name):
    seed,n,alpha,repeat,drift = COHORTS[name]
    rng = np.random.default_rng(seed)
    matrices = rng.dirichlet(np.full(N,alpha),size=(n,4,N))
    if repeat:
        matrices[:,2:] = matrices[:,:2]*(1.-drift)+matrices[:,2:]*drift
    events = np.column_stack([rng.integers(x,x+20,size=n) for x in (62,137,220)])
    events[rng.random(n)<.25] = WIDTH
    x = np.empty((n,WIDTH+1),dtype=np.uint8)
    truth = np.empty((n,WIDTH,N),dtype=np.float64)
    x[:,0] = rng.integers(N,size=n)
    u = rng.random((n,WIDTH))
    row = np.arange(n)
    for t in range(WIDTH):
        state = (events<=t).sum(1)
        p = matrices[row,state,x[:,t]]
        truth[:,t] = p
        edges = p.cumsum(-1)
        edges[:,-1] = 1.
        x[:,t+1] = (u[:,t,None]>edges).sum(-1)
    return x,truth,events


def streams(x,margin):
    stationary = baseline(x,"diagonal-rls")[0]
    _,alarms = reset(x,WINDOW,THRESHOLD)
    archive,_ = archive_predict(x,alarms,CAPACITY,margin)
    return stationary,archive


def fuse(x,stationary,archive,share):
    n,steps = x.shape
    p = np.empty_like(stationary)
    log_odds = np.zeros(n,dtype=np.float64)
    route_total = np.zeros(n)
    ref = np.arange(n)
    for t in range(steps):
        log_a = -np.logaddexp(0.,-log_odds)
        log_s = -np.logaddexp(0.,log_odds)
        if share:
            log_a = np.logaddexp(np.log1p(-share)+log_a,np.log(share*.5))
            log_s = np.logaddexp(np.log1p(-share)+log_s,np.log(share*.5))
        weight_a,weight_s = np.exp(log_a),np.exp(log_s)
        p[:,t] = weight_s[:,None]*stationary[:,t]+weight_a[:,None]*archive[:,t]
        route_total += weight_a
        if t+1<steps:
            y=x[:,t+1]
            log_odds = log_a-log_s+np.log(archive[ref,t,y])-np.log(stationary[ref,t,y])
    return p,route_total/steps


def path_fixture(x,p,q,mixed):
    y = x[:,1:,None]
    log_options = [np.take_along_axis(np.log(f[:, :-1]),y,axis=-1)[:,:,0].sum(-1)
                   for f in (p,q,mixed)]
    first,second,observed = log_options
    np.testing.assert_allclose(observed,np.logaddexp(first,second)-np.log(2.),rtol=0,atol=1e-10)
    assert np.max(np.maximum(first,second)-observed)<=np.log(2.)+1e-10


def freeze(work,reference):
    src = read(reference)
    assert src["primary_passed"] and src["selected_margin"] is not None
    spec_path = reference.with_name("ld-regime-archive-manifest.json")
    assert src["manifest_sha256"]==file_hash(spec_path)
    previous = set(read(spec_path)["cohort_sha256"].values())
    own = {name:pins(data(name)) for name in COHORTS}
    assert len(set(own.values()))==len(own) and not set(own.values())&previous
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/"manifest.json",{
        "protocol":PROTOCOL,"sources":{s:file_hash(ROOT/s) for s in SOURCES},
        "archive_result_sha256":file_hash(reference),"archive_margin":src["selected_margin"],
        "cohort_sha256":own,"cohorts":COHORTS,"share_candidates":RATES,"initial_archive_probability":.5,
        "development_goal":"minimize average whole-episode expected NLL on new returning and novel streams, among settings with early return delta <=0.02 and late retained delta <=0.01 vs stationary",
        "primary":"paired upper bound <=0.02 on first 32 steps after returns under both return cohorts, at least 0.02 lower whole expected NLL on novel vs stationary with upper below zero, and <=0.01 retained loss increase in all cohorts",
        "fallback":"when no candidate passes development, use stationary as the locked policy",
    })


def lock(work):
    f=work/"manifest.json"
    s=read(f)
    assert s["protocol"]==PROTOCOL and all(file_hash(ROOT/n)==h for n,h in s["sources"].items())
    return f,s


def select(work):
    f,s=lock(work)
    cohorts={}
    for label in ("dev-return","dev-novel"):
        bench=data(label)
        assert pins(bench)==s["cohort_sha256"][label]
        x=bench[0][:,:-1]
        ps,pa = streams(x,s["archive_margin"])
        cohorts[label]=(bench,x,ps,pa,metrics(bench,ps))
    grid=[]
    for rate in RATES:
        cell={}
        for label,(bench,x,ps,pa,base) in cohorts.items():
            fused,_=fuse(x,ps,pa,rate)
            m=metrics(bench,fused)
            cell[label]={k:float((v-base[k]).mean()) for k,v in m.items()}
        eligible=(cell["dev-return"]["repeat32"]<=.02 and all(m["late_retained"]<=.01 for m in cell.values()))
        grid.append({"rate":rate,"eligible":eligible,"delta_vs_stationary":cell,
                     "objective":float(np.mean([m["overall_expected"] for m in cell.values()]))})
    best=min((m for m in grid if m["eligible"]),key=lambda r:r["objective"],default=None)
    write_json(work/"selection.json",{"protocol":PROTOCOL,"manifest_sha256":file_hash(f),
                                      "selected_share":None if best is None else best["rate"],"cells":grid})


def assess(work):
    f,s=lock(work)
    path=work/"selection.json"
    picked=read(path)
    assert picked["manifest_sha256"]==file_hash(f)
    rate=picked["selected_share"]
    rng=np.random.default_rng(999097)
    result={}
    for label in tuple(COHORTS)[2:]:
        cohort=data(label)
        assert pins(cohort)==s["cohort_sha256"][label]
        x=cohort[0][:,:-1]
        ps,pa=streams(x,s["archive_margin"])
        static=(ps+pa)*.5
        cumulative,beta=fuse(x,ps,pa,0.)
        path_fixture(x,ps,pa,cumulative)
        changed=x[:64].copy()
        changed[:,95:]=(changed[:,95:]+1)%N
        cs,ca=streams(changed,s["archive_margin"])
        perturbed,_=fuse(changed,cs,ca,0. if rate is None else rate)
        pred,weight=(ps,np.zeros(len(x))) if rate is None else fuse(x,ps,pa,rate)
        assert np.array_equal((cs if rate is None else perturbed)[:,:95],pred[:64,:95])
        raw={"stationary":ps,"archive":pa,"static-midpoint":static,"global-posterior":cumulative,"selected-mixture":pred}
        scores={a:metrics(cohort,p) for a,p in raw.items()}
        base=scores["stationary"]
        compared={a:{k:interval(v[k]-base[k],rng) for k in base} for a,v in scores.items()}
        costs=[]
        for _ in range(4):
            begin=perf_counter()
            if rate is not None:
                fuse(x,ps,pa,rate)
            costs.append(perf_counter()-begin)
        result[label]={"means":{a:{k:float(v.mean()) for k,v in r.items()} for a,r in scores.items()},
                       "versus_stationary":compared,"archive_prior_mean":float(weight.mean()),
                       "global_archive_prior_mean":float(beta.mean()),"fuse_seconds_median":median(costs)}
    table=[x["versus_stationary"]["selected-mixture"] for x in result.values()]
    guard=all(m["late_retained"]["interval"][1]<=.01 for m in table)
    devret=all(result[n]["versus_stationary"]["selected-mixture"]["repeat32"]["interval"][1]<=.02
               for n in ("return","drifting-return"))
    novel=result["novel"]["versus_stationary"]["selected-mixture"]["overall_expected"]
    truth=guard and devret and novel["delta"]<=-.02 and novel["interval"][1]<0.
    write_json(work/"result.json",{"protocol":PROTOCOL,"manifest_sha256":file_hash(f),"selection_sha256":file_hash(path),
        "share":rate,"result":result,"primary_passed":truth,"retention_passed":guard,"early_return_passed":devret,
        "posterior_storage":"FP64 normalized log odds", "global_mixture_path_identity_checked":True,"suffix_counterfactual_passed":True,
        "cpu_timing_scope":"fusion of precomputed expert probability traces; includes output allocation"})


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("phase",choices=("freeze","select","test"))
    a.add_argument("work",type=Path)
    a.add_argument("--archive-result",type=Path)
    p=a.parse_args()
    if p.phase=="freeze":
        freeze(p.work,p.archive_result)
    else:
        {"select":select,"test":assess}[p.phase](p.work)
