#!/usr/bin/env python3
"""Determine how much exact-score sufficiency can gain from a shared cutoff."""
import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import stable
from kam_adapter_preservation import SEEDS,digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES
from summarize_kam_distant_ablation import margin_panel
from summarize_kam_native_sufficiency_fit import OBJECTIVES
from summarize_kam_sufficiency_readout_precision import PROTOCOL as BASE

PROTOCOL="kam-sufficiency-threshold-calibration-v1"


def panel_scores(rows,cases):
    ordered=[(r["id"]+"@"+c,r["family"],o) for r in cases for c in CLASSES for o in (0,1)]
    values=[r | {"margin":r["margins"]["factored64"]} for r in rows]
    signed=margin_panel(values,ordered,exact=True).reshape(len(cases),2)
    return signed*np.array([1,-1])


def score(x,t):
    accepted,rejected=x[:,0]>t,x[:,1]<t
    return {"present_accuracy":accepted.astype(float),"rejection":rejected.astype(float),
            "balanced":.5*(accepted.astype(float)+rejected),"both":(accepted&rejected).astype(float)}


def candidates(x):
    edges=np.unique(x)
    assert np.isfinite(edges).all() and edges.size
    mids=edges[:-1]+.5*(edges[1:]-edges[:-1])
    return np.unique(np.r_[np.nextafter(edges[0],-np.inf),mids,np.nextafter(edges[-1],np.inf),0.])


def choose(x,objective):
    thresholds=candidates(x)
    pos=x[:,0,None]>thresholds[None,:]
    neg=x[:,1,None]<thresholds[None,:]
    value=(pos & neg).mean(axis=0) if objective=="both" else .5*(pos.mean(axis=0)+neg.mean(axis=0))
    best=np.flatnonzero(value==value.max())
    return min((float(thresholds[i]) for i in best),key=lambda t:(abs(t),t))


def compare(base,alternate,family):
    return {k:continuous_interval(np.stack([t[k] for t in alternate])-np.stack([t[k] for t in base]),family)
            for k in base[0]}


def means(results):
    return {k:{"mean":float(np.mean([r[k] for r in results])),
               "by_seed":[float(np.mean(r[k])) for r in results]} for k in results[0]}


def analyze(x,y,family,external_family,folds):
    baselines=[score(a,0.) for a in x]
    test_baseline=[score(b,0.) for b in y]
    floor, oracle_both,oracle_balanced,external, thresholds = [],[],[],[],[]
    for native,exact in zip(x,y,strict=True):
        selected=choose(native,"balanced")
        external.append(score(exact,selected))
        oracle_both.append(score(native,choose(native,"both")))
        oracle_balanced.append(score(native,selected))
        internal=[]
        for k in range(4):
            calibration=folds!=k
            assert calibration.any() and (~calibration).any()
            internal.append(choose(native[calibration],"balanced"))
        floor.append(score(native,np.asarray(internal)[folds]))
        thresholds.append({"all_native":selected,"crossfit":internal})
    rank=[float((data[:,0]>data[:,1]).mean()) for data in x]
    return {"native":{"default":means(baselines),"crossfit":means(floor),
                     "crossfit_minus_default":compare(baselines,floor,family),
                     "oracle_both":means(oracle_both),"oracle_balanced":means(oracle_balanced),
                     "model_rankable_by_pair":rank},
            "exact_late":{"default":means(test_baseline),"native_frozen":means(external),
                          "native_frozen_minus_default":compare(test_baseline,external,external_family)},
            "thresholds":thresholds}


def summarize(work):
    native_path=work/"native-sufficiency-broad"/"test"/"manifest.json"
    exact_path=work/"musique-oracle-answerability"/"manifest.json"
    native,exact=(read(p)["cases"] for p in (native_path,exact_path))
    assert len(native)==116 and len(exact)==60
    for key in ("id","family"):
        assert {r[key] for r in native}.isdisjoint(r[key] for r in exact)
    family=np.asarray([r["family"] for r in native])
    exact_family=np.asarray([r["family"] for r in exact])
    order=sorted(set(family),key=lambda f:stable(PROTOCOL+f))
    mapping={f:i%4 for i,f in enumerate(order)}
    folds=np.asarray([mapping[f] for f in family])
    assert np.bincount(folds).min()>=16
    results,hashes = {},{}
    for policy in ("protected","flash"):
        results[policy]={}
        for obj in OBJECTIVES:
            source=[work/f"sufficiency-readout-{seed}-{obj}.json" for seed in SEEDS]
            arms=list(map(read,source))
            for seed,p,r in zip(SEEDS,source,arms,strict=True):
                assert (r["protocol"],r["seed"],r["objective"])==(BASE,seed,obj)
                assert r["native_sha256"]==digest(native_path) and r["exact_sha256"]==digest(exact_path)
                hashes[p.stem]=digest(p)
            x=[panel_scores(r["outcomes"][policy]["native"]["8192"],native) for r in arms]
            y=[panel_scores(r["outcomes"][policy]["exact"]["late"],exact) for r in arms]
            results[policy][obj]=analyze(x,y,family,exact_family,folds)
    return {"protocol":PROTOCOL,"native_sha256":digest(native_path),"exact_sha256":digest(exact_path),
            "raw_sha256":hashes,"native_fold_sizes":np.bincount(folds).tolist(),"results":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work))
