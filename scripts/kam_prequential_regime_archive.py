#!/usr/bin/env python3
"""Test reactivation of stored sufficient statistics under recurring regimes."""

import argparse
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from kam_math_kl_protocol import write_json
from kam_markov_prequential_readouts import ALPHA, N, predict as baseline
from kam_mixed_capability_acquisition import ROOT, file_hash
from kam_prequential_conditional_reset import interval, reset
from kam_prequential_window_evidence import log_marginal, pins, predictive_factors
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-returning-regime-archive-v1"
WIDTH = 352
WINDOW, THRESHOLD = 12, 8.
CAPACITY, MIN_STORED = 4, 24
MARGINS = (0.,2.,4.,6.)
COHORTS = {
    "dev-return": (998167,512,.5,True,0.),
    "dev-novel": (998173,512,.5,False,0.),
    "return": (998197,1024,.5,True,0.),
    "shifted-return": (998201,1024,.33,True,.20),
    "novel": (998203,1024,.5,False,0.),
}
SOURCES = ("scripts/kam_prequential_regime_archive.py","scripts/kam_prequential_window_evidence.py",
           "scripts/kam_prequential_conditional_reset.py","scripts/kam_markov_prequential_readouts.py")


def data(name):
    seed,rows,alpha,returning,drift = COHORTS[name]
    rng = np.random.default_rng(seed)
    matrices = rng.dirichlet(np.full(N,alpha),size=(rows,4,N))
    if returning:
        for i in (2,3):
            matrices[:,i] = (1-drift)*matrices[:,i-2]+drift*matrices[:,i]
    roots = (68,145,228)
    events = np.column_stack([rng.integers(t,t+14,size=rows) for t in roots])
    retained = rng.random(rows)<.25
    events[retained] = WIDTH
    seq = np.empty((rows,WIDTH+1),dtype=np.uint8)
    seq[:,0] = rng.integers(N,size=rows)
    truth = np.empty((rows,WIDTH,N),dtype=np.float64)
    u = rng.random((rows,WIDTH))
    ref = np.arange(rows)
    for i in range(WIDTH):
        stage = (events<=i).sum(axis=1)
        p = matrices[ref,stage,seq[:,i]]
        truth[:,i] = p
        cdf = p.cumsum(axis=-1)
        cdf[:,-1] = 1.
        seq[:,i+1] = (u[:,i,None]>cdf).sum(axis=-1)
    return seq,truth,events


def archive_predict(tokens,alarms,capacity,margin):
    if not 0<=capacity<=CAPACITY:
        raise ValueError("Unsupported archive capacity")
    n,width = tokens.shape
    cell,row = predictive_factors(width)
    ref = np.arange(n)
    active = np.zeros((n,N,N),dtype=np.int16)
    recent = np.zeros_like(active)
    previous = np.zeros((n,capacity,N,N),dtype=np.int16)
    seen = np.zeros((n,capacity),dtype=bool)
    next_slot = np.zeros(n,dtype=np.int16)
    reactivated = np.zeros(tokens.shape,dtype=bool)
    forecasts = np.empty((n,width,N),dtype=np.float64)
    for t,x in enumerate(tokens.T):
        counts = active[ref,x]+ALPHA
        forecasts[:,t] = counts/counts.sum(axis=-1,keepdims=True)
        if t+1==width:
            break
        y = tokens[:,t+1]
        active[ref,x,y] += 1
        recent[ref,x,y] += 1
        if t>=WINDOW:
            recent[ref,tokens[:,t-WINDOW],tokens[:,t-WINDOW+1]] -= 1
        reset_ids = np.flatnonzero(alarms[:,t+1])
        if not len(reset_ids):
            continue
        window = recent[reset_ids]
        saved = active[reset_ids]-window
        assert saved.min()>=0
        active[reset_ids] = window
        if not capacity:
            continue
        keep = saved.sum(axis=(-2,-1))>=MIN_STORED
        admit = reset_ids[keep]
        slots = next_slot[admit]
        previous[admit,slots] = saved[keep]
        seen[admit,slots] = True
        next_slot[admit] = (slots+1)%capacity
        pool = previous[reset_ids]
        fresh = log_marginal(window,cell,row)
        historical = log_marginal(pool+window[:,None],cell,row)-log_marginal(pool,cell,row)
        historical[~seen[reset_ids]] = -np.inf
        position = historical.argmax(axis=1)
        reuse = historical[np.arange(len(position)),position] > fresh+margin
        restored_id = reset_ids[reuse]
        active[restored_id] = previous[restored_id,position[reuse]]+recent[restored_id]
        reactivated[restored_id,t+1] = True
    return forecasts,reactivated


def metrics(batch,p):
    tokens,truth,events = batch
    np.testing.assert_allclose(p.sum(-1),1.,rtol=0,atol=2e-13)
    expected = -(truth*np.log(p)).sum(-1)
    retained = events[:,0]==WIDTH
    loc = np.flatnonzero(~retained)
    change = events[~retained]
    after = change[:,1:,None]+np.arange(32)
    returns = expected[loc[:,None,None],after].mean((1,2))
    after_first = change[:,0,None]+np.arange(32)
    return {"repeat32":returns,"first32":expected[loc[:,None],after_first].mean(1),
            "late_retained":expected[retained,-64:].mean(-1),
            "overall_expected":expected.mean(-1),
            "overall_sampled":-np.take_along_axis(np.log(p),tokens[:,1:,None],axis=-1).mean((1,2))}


def fixture():
    a = data("dev-return")[0][:64,:-1]
    p,events = reset(a,WINDOW,THRESHOLD)
    empty,used = archive_predict(a,events,0,0.)
    assert np.array_equal(empty,p) and not used.any()
    pm,reused = archive_predict(a,events,CAPACITY,0.)
    future = a.copy()
    future[:,144:] = (future[:,144:]+1)%N
    _,swapped = reset(future,WINDOW,THRESHOLD)
    pf,used_future = archive_predict(future,swapped,CAPACITY,0.)
    assert np.array_equal(pm[:,:144],pf[:,:144]) and np.array_equal(reused[:,:144],used_future[:,:144])
    assert not (reused&~events).any()


def freeze(work):
    fixture()
    hashes = {n:pins(data(n)) for n in COHORTS}
    assert len(set(hashes.values()))==len(COHORTS)
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/"manifest.json",{
        "protocol":PROTOCOL,"source_sha256":{p:file_hash(ROOT/p) for p in SOURCES},
        "cohorts":COHORTS,"cohort_sha256":hashes,"width":WIDTH,"window":WINDOW,
        "trigger":THRESHOLD,"capacity":CAPACITY,"minimum_archived_count":MIN_STORED,
        "past_count_eviction":"FIFO","comparison_margins":MARGINS,
        "primary":"archive minus exactly same reset path in early expected NLL at the second and third changes, window 32; require -0.01 mean and paired upper below zero on both returning cohorts",
        "guardrail":"upper paired retention bound 0.01 nats on all cohorts and early novel guardrail 0.02 nats versus same-source resets",
        "fidelity":"reuse decisions occur after newly observed targets; the reset schedule is identical to the isolated CUSUM stream",
    })


def protocol(work):
    f=work/"manifest.json"
    s=read(f)
    assert s["protocol"]==PROTOCOL and all(file_hash(ROOT/p)==v for p,v in s["source_sha256"].items())
    return f,s


def select(work):
    f,s=protocol(work)
    dev={}
    for label in ("dev-return","dev-novel"):
        batch=data(label)
        assert pins(batch)==s["cohort_sha256"][label]
        tokens=batch[0][:,:-1]
        p,alarms=reset(tokens,WINDOW,THRESHOLD)
        dev[label]=(batch,tokens,alarms,metrics(batch,p))
    grid=[]
    for m in MARGINS:
        rows={}
        for label,(batch,x,alarms,base) in dev.items():
            p,_=archive_predict(x,alarms,CAPACITY,m)
            actual=metrics(batch,p)
            rows[label]={k:float((v-base[k]).mean()) for k,v in actual.items()}
        valid=(rows["dev-novel"]["repeat32"]<=.02
               and max(v["late_retained"] for v in rows.values())<=.01)
        grid.append({"margin":m,"eligible":valid,"development":rows})
    selected=min((r for r in grid if r["eligible"]),
                 key=lambda r:r["development"]["dev-return"]["repeat32"],default=None)
    write_json(work/"selection.json",{"protocol":PROTOCOL,"manifest_sha256":file_hash(f),
                                      "margin":None if selected is None else selected["margin"],"grid":grid})


def assess(work):
    f,s=protocol(work)
    pick=work/"selection.json"
    chosen=read(pick)
    assert chosen["manifest_sha256"]==file_hash(f)
    margin=chosen["margin"]
    rng=np.random.default_rng(998209)
    result={}
    for name in tuple(COHORTS)[2:]:
        batch=data(name)
        assert pins(batch)==s["cohort_sha256"][name]
        x=batch[0][:,:-1]
        method=("stationary","same-resets","one-slot","four-slot")
        timing={k:[] for k in method}
        raw={}
        for _ in range(4):
            for label in rng.permutation(method):
                begin=perf_counter()
                if label=="stationary":
                    p=baseline(x,"diagonal-rls")[0]
                    activations=np.zeros(x.shape,dtype=bool)
                else:
                    p,alarms=reset(x,WINDOW,THRESHOLD)
                    activations=np.zeros(x.shape,dtype=bool)
                    if label!="same-resets" and margin is not None:
                        p,activations=archive_predict(x,alarms,1 if label=="one-slot" else CAPACITY,margin)
                timing[label].append(perf_counter()-begin)
                raw[label]=p,activations
        summary={m:metrics(batch,value[0]) for m,value in raw.items()}
        pairs={f"{a}_minus_{b}":{k:interval(summary[a][k]-summary[b][k],rng) for k in summary[a]}
               for a,b in (("four-slot","same-resets"),("four-slot","stationary"),
                           ("one-slot","same-resets"),("same-resets","stationary"),
                           ("four-slot","one-slot"))}
        event=batch[2]
        changed=event[:,0]<WIDTH
        later=event[changed,1:,None]+np.arange(32)
        reuse={}
        for m,(_,active) in raw.items():
            achieved=active[np.flatnonzero(changed)[:,None,None],later].any(axis=2)
            reuse[m]={"repeat_with_reactivation":int(achieved.sum()),"repeats":int(achieved.size),
                      "all_reactivations":int(active.sum()),
                      "retained_with_reactivation":int(active[~changed].any(axis=-1).sum())}
        result[name]={"metrics":{m:{k:float(v.mean()) for k,v in row.items()} for m,row in summary.items()},
                      "pairs":pairs,"reactivation":reuse,"seconds_median":{a:median(t) for a,t in timing.items()}}
    positive=True
    for name in ("return","shifted-return"):
        p=result[name]["pairs"]["four-slot_minus_same-resets"]["repeat32"]
        positive &= p["delta"]<=-.01 and p["interval"][1]<0
    upper=[r["pairs"]["four-slot_minus_same-resets"]["late_retained"]["interval"][1] for r in result.values()]
    novel=result["novel"]["pairs"]["four-slot_minus_same-resets"]["repeat32"]["interval"][1]
    write_json(work/"result.json",{
        "protocol":PROTOCOL,"manifest_sha256":file_hash(f),"selection_sha256":file_hash(pick),
        "primary_passed":bool(positive and max(upper)<=.01 and novel<=.02),"selected_margin":margin,
        "results":result,"persistent_count_bytes":{"active_plus_recent":2*N*N*2,"four_archived":CAPACITY*N*N*2},
        "timing_scope":"single-thread CPU replay, including shared reset detector and forecast allocation",
    })


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","select","test"))
    p.add_argument("work",type=Path)
    a=p.parse_args()
    {"freeze":freeze,"select":select,"test":assess}[a.phase](a.work)
