#!/usr/bin/env python3
"""Measure whether changing early memory learning improves causal held-out utility."""

import argparse
from pathlib import Path

import numpy as np

from kam_math_kl_protocol import write_json
from kam_mixed_sparse_warmup import MODES,PROTOCOL,SEEDS,STEPS,TASKS,WIDTHS,file_hash,name
from prepare_kam_qasper_sufficiency import read

REFERENCE = "static-lr1"


def summarize(work,output):
    manifest=work/"manifest.json"
    p=read(manifest)
    assert p["protocol"]==PROTOCOL
    raw,runs,gpus={},[],set()
    for seed in SEEDS:
        file=work/f"ld-warmup-{seed}.json"
        r=read(file)
        assert r["manifest_sha256"]==file_hash(manifest) and r["steps"]==STEPS and r["seed"]==seed
        assert set(r["outcomes"])==set(p["modes"])
        raw[file.stem]=file_hash(file)
        runs.append(r["outcomes"])
        gpus.add(r["gpu"])
    assert len(gpus)==1

    n=len(runs[0][REFERENCE]["native"]["48"]["association"]["loss"])
    picks=np.random.default_rng(811159).integers(n,size=(10000,n))
    def paired(x):
        return {"delta":float(x.mean()),"by_seed":x.mean(1).tolist(),
                "ci95":np.quantile(x.mean(0)[picks].mean(1),[.025,.975]).tolist()}

    def collect(method,status,w,t,key):
        return np.asarray([r[method][status][w][t][key] for r in runs],dtype=float)

    outcomes={}
    for setting in (name(*cell) for cell in MODES):
        row={}
        for width in map(str,WIDTHS):
            row[width]={}
            for task in TASKS:
                intact=collect(setting,"native",width,task,"loss")
                effect=collect(setting,"disabled",width,task,"loss")-intact
                before=collect(REFERENCE,"native",width,task,"loss")
                baseline=collect(REFERENCE,"disabled",width,task,"loss")-before
                accuracy=collect(setting,"native",width,task,"right")
                ref_right=collect(REFERENCE,"native",width,task,"right")
                row[width][task]={"causal_utility":paired(effect),"extra_causal_utility":paired(effect-baseline),
                                  "accuracy":float(accuracy.mean()),"accuracy_vs_static_lr1":paired(accuracy-ref_right),
                                  "nll":float(intact.mean())}
        outcomes[setting]=row
    primary=outcomes["annealed-lr1"]["48"]["association"]
    e=primary["extra_causal_utility"]
    good = (e["delta"]>=p["practical_causal_utility"] and e["ci95"][0]>0
            and sum(x>0. for x in e["by_seed"])>=2
            and primary["accuracy_vs_static_lr1"]["ci95"][0]>=-p["heldout_accuracy_guardrail_points"]/100.)
    write_json(output,{"protocol":"kam-ld07-mixed-sparse-warmup-summary-v1","manifest_sha256":file_hash(manifest),
                       "raw_sha256":raw,"gpu":next(iter(gpus)),"primary":primary,"primary_passed":bool(good),
                       "outcomes":outcomes,"training":{
                           condition:[{k:r[condition][k] for k in ("train_seconds","peak_allocated_bytes","gradient_timeline")}
                                      for r in runs] for condition in p["modes"]},
                       "bootstrap_scope":"fixed seed pairs; paired episode resampling"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    summarize(a.work,a.output)
