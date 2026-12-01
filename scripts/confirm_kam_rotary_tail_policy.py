#!/usr/bin/env python3
"""Confirm a fixed tail-preserving phase rule on fresh pairs and unseen widths."""

import argparse
from pathlib import Path

import numpy as np
import torch

from audit_kam_rotary_placement_sweep import ARMS, SEEDS, attest_fit, check_parent
from eval_kam_rotary_position_policy import CASES, evaluate, pins
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import OPTIONS, ROOT, extract, file_hash, model
from kam_mixed_rotary_replication import SOURCES as PARENT_SOURCES, rotary
from prepare_kam_qasper_sufficiency import read
from summarize_kam_mixed_rotary_replication import paired_intervals

PROTOCOL = "kam-ld04-confirm-rotary-tail-v1"
CANDIDATE = "last-protect-tail-0.375"
WIDTHS = (48, 80, 112, 144, 160, 192)
N = 768
SOURCES = (*PARENT_SOURCES, "scripts/confirm_kam_rotary_tail_policy.py",
           "scripts/eval_kam_rotary_position_policy.py", "scripts/audit_kam_rotary_placement_sweep.py",
           "scripts/summarize_kam_mixed_rotary_replication.py")


def panel_data():
    out = {}
    for width in WIDTHS:
        rng = np.random.default_rng(np.random.SeedSequence([992873,width]))
        keys = rng.random((N,16)).argsort(axis=1)[:,:12]+24
        values = rng.integers(OPTIONS,size=keys.shape)
        which = rng.integers(12,size=N)
        rows = np.arange(N)
        gold = values[rows,which]
        other = (gold+rng.integers(1,OPTIONS,size=N))%OPTIONS
        labels = np.stack((gold,other)).astype(np.uint8)
        block = np.stack((keys,values),axis=-1).reshape(N,-1)
        filler = rng.integers(56,64,size=(N,width-26),dtype=np.uint8)
        marker = np.full((N,1),66)
        query = keys[rows,which,None]
        starts = (width-27,(width-25)//2,3)
        out[width] = {}
        for place,start in zip(CASES,starts,strict=True):
            first = np.concatenate((marker,filler[:,:start-1],block,filler[:,start-1:],query),axis=1).astype(np.uint8)
            second = first.copy()
            second[rows,start+2*which+1] = other
            assert ((first!=second).sum(axis=1)==1).all()
            assert np.array_equal(np.concatenate((first[:,1:start],first[:,start+24:-1]),axis=1),filler)
            mirrors = np.stack((first,second))
            for side,truth in zip(mirrors,labels,strict=True):
                assert all(extract(x,2)==y for x,y in zip(side,truth,strict=True))
            out[width][place] = (mirrors,labels)
    return out


def freeze(work,parent,prior):
    sig = check_parent(parent)
    before = read(prior)
    assert before["selected_policy"]=="last-linear-0.375" and not before["passed"]
    fresh = pins(panel_data())
    prior_lock = read(prior.with_name("ld-rotary-position-policy-manifest.json"))
    assert file_hash(prior.with_name("ld-rotary-position-policy-manifest.json"))==before["manifest_sha256"]
    used = {v for phase in prior_lock["panels"].values() for width in phase.values() for v in width.values()}
    assert not used.intersection(v for width in fresh.values() for v in width.values())
    fits = {f"{a}-{seed}":attest_fit(parent,sig,a,seed) for a in ARMS for seed in SEEDS}
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/"manifest.json",{
        "protocol":PROTOCOL,"parent_sha256":sig,"sources":{f:file_hash(ROOT/f) for f in SOURCES},
        "parent_policy_result_sha256":file_hash(prior),"panel_sha256":fresh,"fits":fits,"n":N,
        "policy":CANDIDATE,"widths":WIDTHS,"unseen_widths":[144,192],
        "registered_gate":"160-token middle joint recall +10 points, positive crossed interval and four favorable seeds in each model, with near lower bound no worse than -2 points for either model at every width",
    })


def run(work,parent,arm,seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    f = work/"manifest.json"
    lock = read(f)
    assert lock["protocol"]==PROTOCOL and all(file_hash(ROOT/n)==h for n,h in lock["sources"].items())
    identity = f"{arm}-{seed}"
    signature = check_parent(parent)
    assert lock["parent_sha256"]==signature and lock["fits"][identity]==attest_fit(parent,signature,arm,seed)
    panels = panel_data()
    assert pins(panels)==lock["panel_sha256"]
    net = model(seed,arm,"cpu")
    rotary(net,"cpu")
    net.load_state_dict(torch.load(parent/f"ld-rotary-{identity}.pt",map_location="cpu",weights_only=True)["model"])
    result = {p:evaluate(net,panels,p,"cpu",True) for p in ("native",CANDIDATE)}
    write_json(work/f"ld-rotary-tail-{identity}.json",{
        "protocol":PROTOCOL,"manifest_sha256":file_hash(f),"identity":identity,
        "fit":lock["fits"][identity],"outcomes":result,
    })


def summary(work,output):
    f = work/"manifest.json"
    lock = read(f)
    sig = file_hash(f)
    rows,receipts = {},{}
    for a in ARMS:
        for s in SEEDS:
            identity = f"{a}-{s}"
            p = work/f"ld-rotary-tail-{identity}.json"
            r = read(p)
            assert (r["protocol"],r["manifest_sha256"],r["identity"],r["fit"])==(PROTOCOL,sig,identity,lock["fits"][identity])
            rows[a,s],receipts[p.stem] = r["outcomes"],file_hash(p)
    table = {}
    for a in ARMS:
        for w in WIDTHS:
            for place in CASES:
                def content(policy):
                    v = np.asarray([rows[a,s][policy][str(w)][place]["joint"] for s in SEEDS],dtype=float)
                    assert v.shape==(len(SEEDS),N)
                    return v
                new,old = content(CANDIDATE),content("native")
                d = paired_intervals(new-old,992911)
                ci = d["paired_seed_and_episode_interval"]
                table.setdefault(a,{}).setdefault(str(w),{})[place]={
                    "native":float(old.mean()),"tail":float(new.mean()),"difference":d,
                    "near_noninferior":ci[0]>=-.02,
                    "rescue":d["delta"]>=.10 and ci[0]>0 and sum(v>0 for v in d["per_seed"])>=4,
                }
    passed = all(table[a]["160"]["middle"]["rescue"] and all(
        table[a][str(w)]["near"]["near_noninferior"] for w in WIDTHS) for a in ARMS)
    write_json(output,{"protocol":PROTOCOL+"-summary","manifest_sha256":sig,"raw_sha256":receipts,
                       "policy":CANDIDATE,"passed":passed,"test":table})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","run","summary"))
    p.add_argument("work",type=Path)
    p.add_argument("--parent",type=Path)
    p.add_argument("--prior",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.parent,a.prior)
    elif a.phase=="run":
        run(a.work,a.parent,a.arm,a.seed)
    else:
        summary(a.work,a.output)
