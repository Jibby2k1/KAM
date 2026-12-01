#!/usr/bin/env python3
"""Test whether prefix-conditioned resets improve post-change learning and retention."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from kam_math_kl_protocol import write_json
from kam_markov_prequential_readouts import ALPHA, N, predict as original_predict
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-conditional-reset-v1"
WIDTH = 256
WINDOWS = (12,24,48)
TRIGGERS = (1.0,2.0,3.5,5.0,8.0)
COHORTS = {
    "development":(384623,512,.5,1,0),
    "test":(384677,1024,.5,2,0),
    "gradual":(384691,1024,.22,3,10),
}
BASELINES = {"diagonal-rls":None,"constant-step":.06,"discounted-ridge":.97}
PENALTY = .02
COOLDOWN = 8
POST = 16


def draw(name):
    seed,rows,alpha,changes,ramp = COHORTS[name]
    rng = np.random.default_rng(np.random.SeedSequence([583512,seed]))
    matrices = rng.dirichlet(np.full(N,alpha),size=(rows,changes+1,N))
    anchors = (44,112,180)
    events = np.stack([rng.integers(a,a+16,size=rows) for a in anchors[:changes]],axis=1)
    retained = rng.random(rows)<.25
    events[retained]=WIDTH
    ids = np.arange(rows)
    seq = np.empty((rows,WIDTH+1),dtype=np.uint8)
    seq[:,0] = rng.integers(N,size=rows)
    truth = np.empty((rows,WIDTH,N))
    uniform = rng.random((rows,WIDTH))
    for t in range(WIDTH):
        regime = (t>=events).sum(1)
        current = seq[:,t]
        probs = matrices[ids,regime,current]
        if ramp:
            index = (regime-1).clip(min=0)
            frac = np.where(regime>0,(t-events[ids,index]+1)/ramp,1.).clip(0,1)[:,None]
            prev = matrices[ids,index,current]
            probs = prev*(1.-frac)+probs*frac
        truth[:,t] = probs
        bounds = probs.cumsum(1)
        bounds[:,-1] = 1.
        seq[:,t+1] = (bounds<uniform[:,t,None]).sum(1)
    return seq, truth, events


def signature(data):
    seq, _, events = data
    s = sha256(seq.tobytes())
    s.update(events.astype("<i8").tobytes())
    return s.hexdigest()


def reset(tokens, window, trigger):
    rows,steps = tokens.shape
    ref = np.arange(rows)
    stable = np.zeros((rows,N,N),dtype=np.float64)
    recent = np.zeros_like(stable)
    detections = np.zeros((rows,steps),dtype=bool)
    output = np.empty((rows,steps,N))
    alarm = np.zeros(rows)
    last_reset = np.full(rows,-COOLDOWN)
    for t,current in enumerate(tokens.T):
        state = stable[ref,current]+ALPHA
        fast = recent[ref,current]+ALPHA
        p = state/state.sum(1,keepdims=True)
        q = fast/fast.sum(1,keepdims=True)
        output[:,t] = p
        if t+1==steps:
            break
        following = tokens[:,t+1]
        new_evidence = np.log(q[ref,following])-np.log(p[ref,following])-PENALTY
        alarm = np.maximum(0.,alarm+new_evidence)
        stable[ref,current,following] += 1
        recent[ref,current,following] += 1
        if t>=window:
            recent[ref,tokens[:,t-window],tokens[:,t-window+1]] -= 1
        decision = (alarm>=trigger) & (t+1-last_reset>=COOLDOWN)
        stable[decision] = recent[decision]
        alarm[decision] = 0.
        detections[:,t+1] = decision
        last_reset[decision] = t+1
    return output,detections


def risks(data, p):
    seq, truth, events = data
    assert p.shape==truth.shape and p.min()>0. and np.allclose(p.sum(-1),1.,rtol=0.,atol=1e-13)
    log = np.log(p)
    expected = -(truth*log).sum(-1)
    samples = -np.take_along_axis(log,seq[:,1:,None],axis=-1).squeeze(-1)
    isolate = events[:,0]<WIDTH
    post = events[isolate,:,None]+np.arange(POST)
    local = expected[np.flatnonzero(isolate)[:,None,None],post]
    return {"post_change":local.mean((1,2)),
            "late_retained":expected[~isolate,-64:].mean(1),
            "whole_expected":expected.mean(1),"whole_sampled":samples.mean(1)}


def freeze(work):
    work.mkdir(parents=True,exist_ok=True)
    paths = {name:draw(name) for name in COHORTS}
    pins = {name:signature(value) for name,value in paths.items()}
    assert len(set(pins.values()))==len(pins)
    dev = paths["development"]
    base = risks(dev,original_predict(dev[0][:,:-1],"diagonal-rls")[0])
    results = []
    for w,c in product(WINDOWS,TRIGGERS):
        p, events = reset(dev[0][:,:-1],w,c)
        r = risks(dev,p)
        stable = (dev[2][:,0]>=WIDTH)
        results.append({"window":w,"trigger":c,"post_delta":float((r["post_change"]-base["post_change"]).mean()),
                        "retained_delta":float((r["late_retained"]-base["late_retained"]).mean()),
                        "false_reset_fraction":float(events[stable].any(1).mean())})
    feasible = [r for r in results if r["retained_delta"]<=.01 and r["false_reset_fraction"]<=.10]
    if feasible:
        fixed = min(feasible,key=lambda r:(r["post_delta"],r["retained_delta"],r["window"],-r["trigger"]))
    else:
        fixed = min(results,key=lambda r:(r["false_reset_fraction"],r["retained_delta"],r["post_delta"]))
    write_json(work/"manifest.json",{"protocol":PROTOCOL,"script_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
                                     "split_pins":pins,"split_specs":COHORTS,"selection":fixed,"development_grid":results,
                                     "had_feasible_dev_setting":bool(feasible),"state_before_next_symbol":True,
                                     "post_change_expected_gain":.01,"retention_allowance":.01,"retained_false_reset_cap":.10})


def interval(diff,rng):
    n = len(diff)
    draws = np.concatenate([diff[rng.integers(n,size=(500,n))].mean(1) for _ in range(20)])
    return {"delta":float(diff.mean()),"interval":np.quantile(draws,[.025,.975]).tolist()}


def run(work, target):
    p = work/"manifest.json"
    lock = read(p)
    assert lock["protocol"]==PROTOCOL and lock["script_sha256"]==sha256(Path(__file__).read_bytes()).hexdigest()
    rng = np.random.default_rng(384751)
    test = {}
    methods = (*BASELINES,"conditional-reset")
    w,c = (lock["selection"][parameter] for parameter in ("window","trigger"))
    for name in ("test","gradual"):
        material = draw(name)
        assert signature(material)==lock["split_pins"][name]
        symbols,_,truth = material
        x = symbols[:,:-1]
        outcome, elapsed = {},{m:[] for m in methods}
        alarm_out = {}
        for _ in range(5):
            for tag in rng.permutation(methods):
                start = perf_counter()
                if tag=="conditional-reset":
                    forecast, log = reset(x,w,c)
                    alarm_out[tag] = log
                else:
                    forecast = original_predict(x,tag,BASELINES[tag])[0]
                elapsed[tag].append(perf_counter()-start)
                outcome[tag] = forecast
        b = x[:64].copy()
        b[:,96:] = (b[:,96:]+1)%N
        forecast, log = reset(b,w,c)
        assert np.array_equal(forecast[:,:96],outcome["conditional-reset"][:64,:96])
        assert np.array_equal(log[:,:96],alarm_out["conditional-reset"][:64,:96])
        score = {tag:risks(material,p) for tag,p in outcome.items()}
        cold = score["diagonal-rls"]
        compared = {tag:{k:interval(results-cold[k],rng) for k,results in values.items()}
                   for tag,values in score.items() if tag!="diagonal-rls"}
        stable = truth[:,0]>=WIDTH
        alarm = alarm_out["conditional-reset"]
        span = truth[~stable,:,None]+np.arange(POST)
        seen = alarm[np.flatnonzero(~stable)[:,None,None],span].any(2)
        notes = {
            "episodes":len(truth),"retained_episodes":int(stable.sum()),"true_switches":int(span.shape[0]*span.shape[1]),
            "known_changes_with_alarm_16":int(seen.sum()),"retained_episodes_with_alarm":int(alarm[stable].any(1).sum()),
            "max_alarms_per_episode":int(alarm.sum(1).max()),
            "alarm_count_histogram":dict(Counter(map(int,alarm.sum(1)))),
        }
        m = compared["conditional-reset"]
        pr,ret = m["post_change"],m["late_retained"]
        notes["practical_gate"]=(pr["delta"]<=-.01 and pr["interval"][1]<0. and ret["interval"][1]<=.01
                                 and notes["retained_episodes_with_alarm"]<=.10*notes["retained_episodes"])
        test[name] = {"mean":{tag:{k:float(v.mean()) for k,v in val.items()} for tag,val in score.items()},
                      "compared_to_diagonal_rls":compared,"diagnostics":notes,
                      "seconds_median":{tag:median(values) for tag,values in elapsed.items()}}
    write_json(target,{"protocol":PROTOCOL,"manifest_sha256":sha256(p.read_bytes()).hexdigest(),
                       "suffix_counterfactual_passed":True,"results":test,
                       "timing_scope":"batched single-thread predictions with output allocation",
                       "persistent_update_scope":"one observed target at a time per episode"})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("freeze","run"))
    ap.add_argument("work",type=Path)
    ap.add_argument("--output",type=Path)
    a=ap.parse_args()
    if a.phase=="freeze":
        freeze(a.work)
    else:
        run(a.work,a.output)
