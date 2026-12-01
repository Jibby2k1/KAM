#!/usr/bin/env python3
"""Fuse the two exact count forecasters and their posterior mixture in one loop."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from kam_math_kl_protocol import write_json
from kam_markov_prequential_readouts import ALPHA, N
from kam_mixed_capability_acquisition import ROOT, file_hash
from kam_prequential_archive_backoff import COHORTS, data, fuse
from kam_prequential_conditional_reset import COOLDOWN, PENALTY, reset
from kam_prequential_regime_archive import CAPACITY, MIN_STORED, THRESHOLD, WINDOW, archive_predict
from kam_markov_prequential_readouts import predict
from kam_prequential_window_evidence import log_marginal, pins, predictive_factors
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-fused-archive-backoff-v1"
BATCHES = (1,32,1024)
SOURCES = ("scripts/profile_kam_prequential_archive_backoff.py",
           "scripts/kam_prequential_archive_backoff.py", "scripts/kam_prequential_regime_archive.py",
           "scripts/kam_prequential_conditional_reset.py", "scripts/kam_prequential_window_evidence.py",
           "scripts/kam_markov_prequential_readouts.py")


def staged(x,source):
    p = predict(x,"diagonal-rls")[0]
    detector_trace,a = reset(x,WINDOW,THRESHOLD)
    del detector_trace
    q,r = archive_predict(x,a,CAPACITY,source["archive_margin"])
    result,_ = fuse(x,p,q,source["share"])
    return result,a,r


def stepwise(x,source):
    rows,width = x.shape
    ref = np.arange(rows)
    counts = np.zeros((4,rows,N,N),dtype=np.int16)
    stationary,detector,recent,active = counts
    archive = np.zeros((rows,CAPACITY,N,N),dtype=np.int16)
    slot = np.zeros(rows,dtype=np.int16)
    occupied = np.zeros((rows,CAPACITY),dtype=bool)
    alarm = np.zeros(rows)
    last_reset = np.full(rows,-COOLDOWN)
    odds = np.zeros(rows)
    flags = np.zeros(x.shape,dtype=bool)
    reuse = np.zeros_like(flags)
    forecast = np.empty((rows,width,N))
    cell,row = predictive_factors(width)
    share=source["share"]
    margin=source["archive_margin"]
    for t,current in enumerate(x.T):
        slow = stationary[ref,current]+ALPHA
        restored = active[ref,current]+ALPHA
        p = slow/slow.sum(1,keepdims=True)
        q = restored/restored.sum(1,keepdims=True)
        log_a = -np.logaddexp(0.,-odds)
        log_s = -np.logaddexp(0.,odds)
        if share:
            log_a = np.logaddexp(np.log1p(-share)+log_a,np.log(.5*share))
            log_s = np.logaddexp(np.log1p(-share)+log_s,np.log(.5*share))
        forecast[:,t] = np.exp(log_s[:,None])*p + np.exp(log_a[:,None])*q
        if t+1==width:
            break
        next_token = x[:,t+1]
        odds = log_a-log_s+np.log(q[ref,next_token])-np.log(p[ref,next_token])
        ds = detector[ref,current]+ALPHA
        dr = recent[ref,current]+ALPHA
        ps = ds[ref,next_token]/ds.sum(1)
        pr = dr[ref,next_token]/dr.sum(1)
        alarm = np.maximum(0.,alarm+np.log(pr)-np.log(ps)-PENALTY)
        counts[:,ref,current,next_token] += 1
        if t>=WINDOW:
            recent[ref,x[:,t-WINDOW],x[:,t-WINDOW+1]] -= 1
        decision = (alarm>=THRESHOLD)&(t+1-last_reset>=COOLDOWN)
        flags[:,t+1]=decision
        ids = np.flatnonzero(decision)
        if not len(ids):
            continue
        detector[ids]=recent[ids]
        alarm[ids]=0.
        last_reset[ids]=t+1
        window=recent[ids]
        old=active[ids]-window
        active[ids]=window
        save=old.sum(axis=(-2,-1))>=MIN_STORED
        archive[ids[save],slot[ids[save]]]=old[save]
        occupied[ids[save],slot[ids[save]]]=True
        slot[ids[save]]=(slot[ids[save]]+1)%CAPACITY
        book=archive[ids]
        hd=log_marginal(book+window[:,None],cell,row)-log_marginal(book,cell,row)
        hd[~occupied[ids]]=-np.inf
        best=hd.argmax(1)
        take=hd[np.arange(len(ids)),best]>log_marginal(window,cell,row)+margin
        active[ids[take]]=book[np.flatnonzero(take),best[take]]+window[take]
        reuse[ids[take],t+1]=True
    return forecast,flags,reuse


def verify(a,b):
    np.testing.assert_allclose(a[0],b[0],rtol=0,atol=5e-13)
    assert np.array_equal(a[1],b[1]) and np.array_equal(a[2],b[2])
    return float(np.abs(a[0]-b[0]).max())


def freeze(work,source,previous_archive):
    manifest=read(source)
    evidence=read(previous_archive)
    assert manifest["primary_passed"] and evidence["primary_passed"]
    var=manifest["share"]
    settings={"share":var,"archive_margin":evidence["selected_margin"]}
    hashes={name:pins(data(name)) for name in tuple(COHORTS)[2:]}
    inputs=data("return")[0][:64,:-1]
    verify(staged(inputs,settings),stepwise(inputs,settings))
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/"manifest.json",{
        "protocol":PROTOCOL,"sources":{p:file_hash(ROOT/p) for p in SOURCES},
        "mixture_source_sha256":file_hash(source),"archive_source_sha256":file_hash(previous_archive),
        "settings":settings,"batches":BATCHES,"panel_sha256":hashes,"tolerance":5e-13,
        "comparison":"same forecast policy, reference materializes separate probability traces and fused runner shares the recent counts and evaluates in one pass",
        "timing_scope":"warm end-to-end replay including returned forecasts and decision matrices",
    })


def run(work):
    path=work/"manifest.json"
    s=read(path)
    assert s["protocol"]==PROTOCOL and all(file_hash(ROOT/n)==v for n,v in s["sources"].items())
    rng=np.random.default_rng(999191)
    result={}
    for name in s["panel_sha256"]:
        replay=data(name)
        assert pins(replay)==s["panel_sha256"][name]
        result[name]={}
        for n in BATCHES:
            x=replay[0][:n,:-1]
            measurements={"staged":[],"fused":[]}
            calls={"staged":staged,"fused":stepwise}
            final={}
            for _ in range(5):
                for tag in rng.permutation(tuple(calls)):
                    begin=perf_counter()
                    final[tag]=calls[tag](x,s["settings"])
                    measurements[tag].append(perf_counter()-begin)
            largest_prob_delta=verify(final["staged"],final["fused"])
            timing={a:median(t) for a,t in measurements.items()}
            result[name][str(n)]={"max_probability_error":largest_prob_delta,"same_alarms_and_reactivations":True,
                                  "raw_timing_seconds":measurements,"median_seconds": timing,
                                  "fractional_saving":1.-timing["fused"]/timing["staged"]}
    write_json(work/"result.json",{
        "protocol":PROTOCOL,"manifest_sha256":file_hash(path),"results":result,
        "fused_count_table_bytes_per_episode":(4+CAPACITY)*N*N*2,
        "forecast_trace_bytes_per_row":N*8,"live_full_probability_traces":{"staged":3,"fused":1},
    })


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","run"))
    p.add_argument("work",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--archive",type=Path)
    a=p.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.source,a.archive)
    else:
        run(a.work)
