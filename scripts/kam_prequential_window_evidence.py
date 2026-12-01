#!/usr/bin/env python3
"""Compare two prefix-only reset detectors at equal development tuning budgets."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from kam_math_kl_protocol import write_json
from kam_markov_prequential_readouts import ALPHA, N, predict as baseline_predict
from kam_mixed_capability_acquisition import ROOT, file_hash
from kam_prequential_conditional_reset import COOLDOWN, interval, reset as cusum
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-window-evidence-v1"
WIDTH = 320
WINDOWS = (12, 24, 48)
LEVELS = (2., 4., 6., 8.)
POST = 16
STRIDE = 4
DETECTORS = ("cusum-retuned", "window-evidence")
CONTROLS = ("diagonal-rls", "constant-step", "discounted-ridge", "cusum-locked")
COHORTS = {
    "dev-abrupt": (996563, 512, .5, 2, 0, 1., False),
    "dev-gradual": (996571, 512, .5, 2, 12, 1., False),
    "slow-gradual": (996599, 1024, .5, 3, 32, 1., False),
    "rapid-return": (996601, 1024, .5, 3, 0, 1., True),
    "weak": (996607, 1024, .5, 3, 0, .35, False),
    "prior-shift": (996611, 1024, .20, 3, 0, 1., False),
}
SOURCES = ("scripts/kam_prequential_window_evidence.py",
           "scripts/kam_prequential_conditional_reset.py", "scripts/kam_markov_prequential_readouts.py")


def material(name):
    seed, rows, alpha, changes, ramp, fraction, returning = COHORTS[name]
    rng = np.random.default_rng(seed)
    draws = rng.dirichlet(np.full(N,alpha),size=(rows,2 if returning else changes+1,N))
    if returning:
        draws = draws[:,np.arange(changes+1)%2]
    matrices = np.empty_like(draws)
    matrices[:,0] = draws[:,0]
    for regime in range(1,changes+1):
        matrices[:,regime] = (1-fraction)*matrices[:,regime-1]+fraction*draws[:,regime]
    starts = (60, 131, 222) if not returning else (67, 124, 173)
    times = np.column_stack([rng.integers(b,b+16,size=rows) for b in starts[:changes]])
    times[rng.random(rows)<.25] = WIDTH
    token = np.empty((rows,WIDTH+1),dtype=np.uint8)
    token[:,0] = rng.integers(N,size=rows)
    truth = np.empty((rows,WIDTH,N),dtype=np.float64)
    samples = rng.random((rows,WIDTH))
    at = np.arange(rows)
    for i in range(WIDTH):
        regime = (times<=i).sum(1)
        x = token[:,i]
        p = matrices[at,regime,x]
        if ramp:
            prior = (regime-1).clip(min=0)
            weight = np.where(regime>0,(i-times[at,prior]+1)/ramp,1.).clip(0,1)
            p = (1-weight[:,None])*matrices[at,prior,x]+weight[:,None]*p
        truth[:,i] = p
        edge = p.cumsum(axis=1)
        edge[:,-1] = 1.
        token[:,i+1] = (samples[:,i,None]>edge).sum(1)
    return token,truth,times


def pins(data):
    pattern = sha256()
    for x in data:
        pattern.update(x.tobytes())
    return pattern.hexdigest()


def predictive_factors(length):
    k = np.arange(length,dtype=np.float64)
    cell = np.concatenate(([0.],np.cumsum(np.log(ALPHA+k))))
    row = np.concatenate(([0.],np.cumsum(np.log(N*ALPHA+k))))
    return cell,row


def log_marginal(count, cell, row):
    return cell[count].sum(axis=(-2,-1))-row[count.sum(axis=-1)].sum(axis=-1)


def window_detector(tokens,w,level):
    rows, width = tokens.shape
    if width >= np.iinfo(np.int16).max:
        raise ValueError("The signed count representation requires a shorter replay width")
    ref = np.arange(rows)
    slow = np.zeros((rows,N,N),dtype=np.int16)
    left, right = np.zeros_like(slow),np.zeros_like(slow)
    p = np.empty((rows,width,N),dtype=np.float64)
    decisions = np.zeros((rows,width),dtype=bool)
    before = np.zeros(rows,dtype=bool)
    latest = np.full(rows,-COOLDOWN)
    cell,row = predictive_factors(2*w)
    for i,x in enumerate(tokens.T):
        c = slow[ref,x]+ALPHA
        p[:,i] = c/c.sum(axis=1,keepdims=True)
        if i+1==width:
            break
        y = tokens[:,i+1]
        slow[ref,x,y] += 1
        right[ref,x,y] += 1
        if i>=w:
            a,b = tokens[:,i-w],tokens[:,i-w+1]
            right[ref,a,b] -= 1
            left[ref,a,b] += 1
        if i>=2*w:
            left[ref,tokens[:,i-2*w],tokens[:,i-2*w+1]] -= 1
        if i+1>=2*w and (i+1)%STRIDE==0:
            logbf = log_marginal(left,cell,row)+log_marginal(right,cell,row)-log_marginal(left+right,cell,row)
            above = logbf>=level
            use = above & ~before & (i+1-latest>=COOLDOWN)
            decisions[:,i+1] = use
            slow[use] = right[use]
            latest[use] = i+1
            before = above
    return p,decisions


def replay(tokens,method,settings):
    if method in ("cusum-locked","cusum-retuned"):
        return cusum(tokens,*settings)
    if method=="window-evidence":
        return window_detector(tokens,*settings)
    p,_ = baseline_predict(tokens,method,settings)
    return p,np.zeros(tokens.shape,dtype=bool)


def risk(data, forecasts):
    symbols,actual,change = data
    assert forecasts.shape==actual.shape and forecasts.min()>0.
    np.testing.assert_allclose(forecasts.sum(-1),1.,rtol=0,atol=2e-13)
    logs = np.log(forecasts)
    expected = -(actual*logs).sum(axis=-1)
    retain = change[:,0]==WIDTH
    event = change[~retain,:,None]+np.arange(POST)
    local = expected[np.flatnonzero(~retain)[:,None,None],event]
    sample = -np.take_along_axis(logs,symbols[:,1:,None],axis=-1).squeeze(-1)
    return {"post_change":local.mean(axis=(1,2)), "late_retained":expected[retain,-64:].mean(axis=-1),
            "overall_expected":expected.mean(axis=-1),"overall_sampled":sample.mean(axis=-1)}


def fixture():
    cell,row = predictive_factors(8)
    x = np.array([1,2,1,1,3,2,1,1,2])
    def counts(a):
        c = np.zeros((N,N),dtype=int)
        np.add.at(c,(a[:-1],a[1:]),1)
        return c
    def likelihood(a):
        c = np.zeros((N,N),dtype=int)
        out = 0.
        for i,j in zip(a[:-1],a[1:],strict=True):
            out += np.log((ALPHA+c[i,j])/(N*ALPHA+c[i].sum()))
            c[i,j] += 1
        return out
    a,b = counts(x[:5]),counts(x[4:])
    marginals = [log_marginal(t,cell,row) for t in (a,b,a+b)]
    np.testing.assert_allclose(marginals,[likelihood(t) for t in (x[:5],x[4:],x)],rtol=0,atol=5e-15)
    tok = np.tile(x,(32,8))[:,:64]
    forecast,decisions = window_detector(tok,12,4.)
    alt = tok.copy()
    alt[:,40:] = (alt[:,40:]+1)%N
    edit,seen = window_detector(alt,12,4.)
    assert np.array_equal(forecast[:,:40],edit[:,:40]) and np.array_equal(decisions[:,:40],seen[:,:40])


def freeze(work):
    fixture()
    work.mkdir(parents=True,exist_ok=True)
    hashes = {k:pins(material(k)) for k in COHORTS}
    assert len(hashes)==len(set(hashes.values()))
    write_json(work/"manifest.json", {
        "protocol":PROTOCOL,"sources":{f:file_hash(ROOT/f) for f in SOURCES},"cohorts":COHORTS,"cohort_sha256":hashes,
        "width":WIDTH,"settings":list(product(WINDOWS,LEVELS)),"same_tuning_cells_per_detector":len(WINDOWS)*len(LEVELS),
        "prior_cell":ALPHA,"width_of_early_analysis":POST,"window_eval_stride":STRIDE,
        "historical_controls":{"cusum-locked":[12,8.],"constant-step":.06,"discounted-ridge":.97},
        "development_gate":"each panel <=0.01 retained-loss increase and <=0.10 retained reset fraction; minimize mean post-change expected excess loss",
        "primary":"window evidence minus matched retuned CUSUM on slow-gradual and rapid-return, require at least 0.01 nats post-change reduction on both and paired upper below zero; retain near-stationary risk within 0.01 nats",
        "timing":"mean of per-case risks, median warm wall seconds with output allocation in randomly interleaved method order",
    })


def lock(work):
    f = work/"manifest.json"
    s = read(f)
    assert s["protocol"]==PROTOCOL and all(file_hash(ROOT/k)==v for k,v in s["sources"].items())
    return f,s


def select(work):
    path,s = lock(work)
    dev = []
    for name in ("dev-abrupt","dev-gradual"):
        data = material(name)
        assert pins(data)==s["cohort_sha256"][name]
        base = risk(data,baseline_predict(data[0][:,:-1],"diagonal-rls")[0])
        dev.append((name,data,base))
    grid,selected = {},{}
    for tag in DETECTORS:
        cells = []
        for w,g in s["settings"]:
            metrics = {}
            for name,data,base in dev:
                p,alarm = replay(data[0][:,:-1],tag,(w,g))
                r = risk(data,p)
                retain = data[2][:,0]==WIDTH
                metrics[name] = {"early_delta":float((r["post_change"]-base["post_change"]).mean()),
                                 "late_retained_delta":float((r["late_retained"]-base["late_retained"]).mean()),
                                 "retained_alarm_fraction":float(alarm[retain].any(axis=1).mean())}
            valid = all(q["late_retained_delta"]<=.01 and q["retained_alarm_fraction"]<=.1 for q in metrics.values())
            cells.append({"settings":[w,g],"eligible":valid,"dev":metrics,
                          "objective":float(np.mean([q["early_delta"] for q in metrics.values()]))})
        best = min((r for r in cells if r["eligible"]),key=lambda r:r["objective"],default=None)
        selected[tag] = None if best is None else best["settings"]
        grid[tag] = cells
    write_json(work/"selection.json",{"protocol":PROTOCOL,"manifest_sha256":file_hash(path),"selected":selected,"grid":grid})


def assess(work):
    path,s = lock(work)
    selection = work/"selection.json"
    selected = read(selection)
    assert selected["manifest_sha256"]==file_hash(path)
    settings = {"diagonal-rls":None,**s["historical_controls"],**selected["selected"]}
    calls = {a:(a,setting) if a in CONTROLS or setting is not None else ("diagonal-rls",None)
             for a,setting in settings.items()}
    rng = np.random.default_rng(996629)
    result = {}
    for label in tuple(COHORTS)[2:]:
        data = material(label)
        assert pins(data)==s["cohort_sha256"][label]
        x = data[0][:,:-1]
        out,timing = {},{a:[] for a in calls}
        for _ in range(4):
            for a in rng.permutation(tuple(calls)):
                begin = perf_counter()
                forecasts,decisions = replay(x,*calls[a])
                timing[a].append(perf_counter()-begin)
                out[a] = forecasts,decisions
        swapped = x[:64].copy()
        swapped[:,101:] = (swapped[:,101:]+1)%N
        for a in calls:
            p,alarm = replay(swapped,*calls[a])
            assert np.array_equal(p[:,:101],out[a][0][:64,:101])
            assert np.array_equal(alarm[:,:101],out[a][1][:64,:101])
        evaluations = {a:risk(data,v[0]) for a,v in out.items()}
        ref = evaluations["diagonal-rls"]
        compare = {a:{k:interval(e[k]-ref[k],rng) for k in e} for a,e in evaluations.items()}
        comparisons = {k:interval(evaluations["window-evidence"][k]-evaluations["cusum-retuned"][k],rng) for k in ref}
        retain = data[2][:,0]==WIDTH
        event = data[2][~retain,:,None]+np.arange(POST)
        alarms = {}
        for a,(_,alarm) in out.items():
            nearby = alarm[np.flatnonzero(~retain)[:,None,None],event].any(axis=-1)
            alarms[a] = {"episodes":len(x),"retained_cases":int(retain.sum()),
                         "retained_alarm_count":int(alarm[retain].any(axis=1).sum()),
                         "true_changes":nearby.size,"true_changes_with_alarm":int(nearby.sum())}
        practical = {}
        for a in DETECTORS:
            m,q = compare[a]["post_change"],compare[a]["late_retained"]
            practical[a] = m["delta"]<=-.01 and m["interval"][1]<0 and q["interval"][1]<=.01 and (
                            alarms[a]["retained_alarm_count"]<=.10*alarms[a]["retained_cases"])
        result[label] = {"risk":{a:{k:float(v.mean()) for k,v in row.items()} for a,row in evaluations.items()},
                         "versus_stationary":compare,"window_minus_retuned_cusum":comparisons,
                         "pass_versus_stationary":practical,"alarms":alarms,
                         "seconds_median":{a:median(v) for a,v in timing.items()}}
    primary = True
    for label in ("slow-gradual","rapid-return"):
        row = result[label]
        direct = row["window_minus_retuned_cusum"]["post_change"]
        primary &= direct["delta"]<=-.01 and direct["interval"][1]<0 and row["pass_versus_stationary"]["window-evidence"]
    write_json(work/"result.json",{
        "protocol":PROTOCOL,"manifest_sha256":file_hash(path),"selection_sha256":file_hash(selection),
        "settings":settings,"results":result,"primary_passed":bool(primary),
        "suffix_counterfactuals_passed":True,"window_count_state_bytes":3*N*N*np.dtype(np.int16).itemsize,
    })


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","select","test"))
    p.add_argument("work",type=Path)
    a=p.parse_args()
    {"freeze":freeze,"select":select,"test":assess}[a.phase](a.work)
