#!/usr/bin/env python3
"""Separate the gold-oriented joint interaction from nuisance in binding scores."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from kam_math_kl_protocol import write_json


PROTOCOL = "kam-binding-interaction-diagnostic-v1"
HADAMARD = np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]])
PANELS = ("hotpot-unseen-train","twowiki-controlled")
CONDITIONS = ("familiar","new-roles","new-grammar","both-unfamiliar")


def load(root,name):
    score = json.loads((root/f"{name}-summary.json").read_bytes())
    receipts = json.loads(gzip.decompress((root/f"{name}-outcomes.json.gz").read_bytes()))
    assert set(receipts)==set(score["raw_sha256"])
    for key,body in receipts.items():
        assert sha256(body.encode()).hexdigest()==score["raw_sha256"][key]
    return score["raw_sha256"],{key:json.loads(body) for key,body in receipts.items()}


def ci(records,draws):
    values = np.asarray(records)
    return [float(values.mean()),*np.quantile(values[draws].mean(axis=-1),[.025,.975]).tolist()]


def characterize(values,draws):
    # Shape [fit seed, article group, view]. For the fixed reference the seed
    # axis has length one. The second view bit is assignment, the first role.
    assert values.ndim==3 and values.shape[-1]==4 and np.isfinite(values).all()
    coefficients = values@HADAMARD.T/4
    center = coefficients[...,0]
    residual = coefficients[...,1:]@HADAMARD[1:]
    assert np.allclose(center[...,None]+residual,values,atol=2e-14,rtol=2e-14)
    shortfall = -residual.min(axis=-1)
    active = (values>0).all(axis=-1)
    assert np.array_equal(active,center>shortfall)
    sign = center>0
    return {"complete_observed":ci(active.mean(axis=0),draws),"positive_joint":ci(sign.mean(axis=0),draws),
            "positive_joint_incomplete":ci((sign&~active).mean(axis=0),draws),
            "negative_or_zero_joint":ci((~sign).mean(axis=0),draws),
            "joint_gain_over_observed":ci((sign.astype(int)-active).mean(axis=0),draws),
            "median_abs_coefficients":np.median(abs(coefficients),axis=(0,1)).tolist(),
            "median_exact_shortfall":float(np.median(shortfall)),
            "strict_joint_negatives":ci((center<0).mean(axis=0),draws)}


def summarize(root,output):
    fact_sha, factor = load(root,"factorial")
    layout_sha, layout = load(root,"prompt-layout")
    fit = [body for key,body in sorted(factor.items()) if key.startswith("sealed-score-")]
    assert len(fit)==5
    rng = np.random.default_rng(182557)
    e5, reader, controls = {},{},{}
    for panel in PANELS:
        record = [seed["panels"][panel] for seed in fit]
        assert all(r["ids"]==record[0]["ids"] for r in record)
        arms = tuple(record[0]["arms"])
        draws = rng.integers(len(record[0]["ids"]),size=(15000,len(record[0]["ids"])))
        by_arm = {}
        by_control = {}
        for arm in arms:
            one = np.asarray([r["arms"][arm]["signed_margins"] for r in record])
            if arm=="frozen":
                assert (one==one[:1]).all()
                one = one[:1]
            by_arm[arm] = characterize(one,draws)
            by_control[arm] = {mode:float(np.max(np.abs(np.asarray([r["arms"][arm][mode] for r in record]).mean(axis=-1))))
                               for mode in ("only-request","only-note","additive")}
        e5[panel] = by_arm
        controls[panel] = by_control
    for corpus in ("hotpot","twowiki"):
        r = layout[f"prompt-layout-{corpus}"]
        prompts = np.asarray(next(iter(r["scores"].values())))
        count = len(prompts)//(len(CONDITIONS)*8)
        assert count==192
        draws = rng.integers(count,size=(15000,count))
        reader[corpus] = {}
        for mode,row in r["scores"].items():
            both = np.asarray(row).reshape(count,len(CONDITIONS),4,2)
            reader[corpus][mode] = {}
            for idx,condition in enumerate(CONDITIONS):
                choices = both[:,idx]
                pooled = choices.mean(axis=-1)[None,:,:]
                reader[corpus][mode][condition] = characterize(pooled,draws)|{
                    "complete_in_both_orders":ci((choices>0).all(axis=(1,2)),draws),
                    "positive_joint_first_order":ci((choices[...,0].mean(axis=1)>0),draws),
                    "positive_joint_reversed_order":ci((choices[...,1].mean(axis=1)>0),draws),
                }
    assert max(d[c] for panel in controls.values() for d in panel.values() for c in ("only-request","only-note"))<1e-6
    keep = {key:value for key,value in fact_sha.items() if key.startswith("sealed-score-")}
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":keep|layout_sha,
                       "factorial":e5,"lexical_only_controls_max_abs_joint":controls,"reader":reader,
                       "source_sha256":sha256(Path(__file__).read_bytes()).hexdigest()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_directory",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    summarize(args.archive_directory,args.output)
