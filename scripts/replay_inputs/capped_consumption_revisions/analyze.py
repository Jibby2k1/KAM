"""Aggregate fixed-checkpoint consumption performance and calibration."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from data import tape_digest
from reference import card, group_weights, interval, load, logloss, sigmoid
from train import AGES, ARMS, SEEDS, digest


def summarize(z, y, q):
    w = group_weights(q)
    p = sigmoid(z)
    confidence = np.maximum(p, 1-p)
    correct = np.where(z > 0,y,np.where(z < 0,1-y,.5))
    wrong = (correct == 0.)
    wrong_weight = (wrong @ w).mean()
    rows = [card(a,y,q) for a in z]
    bins = []
    for low, high in zip(np.linspace(.5,1.,6)[:-1],np.linspace(.5,1.,6)[1:],strict=True):
        active = (confidence >= low) & ((confidence < high) if high < 1 else (confidence <= high))
        support = (active @ w).mean()
        if support:
            bins.append(dict(low=float(low),high=float(high),mass=float(support),
                             confidence=float((confidence*active @ w).mean()/support),
                             accuracy=float((correct*active @ w).mean()/support)))
    return {key:mean(row[key] for row in rows) for key in rows[0]} | dict(
        confidence=float((confidence @ w).mean()),
        gap=float(((confidence-correct) @ w).mean()),
        wrong_confidence=float((confidence*wrong @ w).mean()/wrong_weight) if wrong_weight else None,
        bins=bins)


def analyze(tapes, models):
    held = [load(tapes,"test",fold) for fold in range(4)]
    train = [tape_digest(load(tapes,"train",fold)) for fold in range(4)]
    sealed_tapes = [tape_digest(d) for d in held]
    records, zs = [], {}
    for seed in SEEDS:
        preds = {}
        for fold in range(4):
            loc = models/f"{fold}-{seed}"
            f = json.loads((loc/"fit.json").read_bytes())
            h = json.loads((loc/"held.json").read_bytes())
            assert (f["fold"],f["seed"],f["tape"],f["exposure"])==(fold,seed,train[fold],24576)
            assert h["tape"]==sealed_tapes[fold] and h["fit"]==digest(loc/"fit.json")
            assert h["predictions"]==digest(loc/"held.npz")
            with np.load(loc/"held.npz",allow_pickle=False) as part:
                for k in part.files:
                    preds.setdefault(k,[]).append(part[k])
            records.append({"fit":f,"held":h})
        for k,v in preds.items():
            zs.setdefault(k,[]).append(np.concatenate(v))
    zs = {k:np.stack(v) for k,v in zs.items()}
    y = np.concatenate([d["labels"][:,0] for d in held])
    q = np.concatenate([d["q"] for d in held])
    ids = np.concatenate([d["sources"] for d in held])
    rev = np.concatenate([4*np.abs(d["signed"]).max(1) for d in held])
    covid = np.isin(q,[8081,8082])
    slices = {"all":np.ones(len(y),bool),"large":rev>=2, "small":rev<2,
              "large_without_2020q2_q3":(rev>=2)&~covid,"2020q2_q3":covid}
    summary = {}
    for role,keep in slices.items():
        labels, dates = y[keep], q[keep]
        curves = {arm:{age:summarize(zs[f"{arm}:{age}"][:,keep],labels,dates)
                       for age in AGES} for arm in ARMS}
        contrasts = {}
        for base in ("signed","gru"):
            for age in AGES:
                diff = logloss(zs[f"{base}:{age}"][:,keep],labels) - logloss(zs[f"capped:{age}"][:,keep],labels)
                result = interval(diff.mean(0),dates)
                by_seed = (diff @ group_weights(dates)).tolist()
                half = 2.7764451052 * stdev(by_seed) / len(by_seed)**.5
                result.update(seed=by_seed,seed_95=[mean(by_seed)-half,mean(by_seed)+half],
                              passed=result["nll_gain"]>=.01 and result["four_quarter_block_95"][0]>0)
                contrasts[f"{base}:{age}"] = result
        summary[role] = dict(rows=int(keep.sum()),quarters=len(set(dates)),ids=len(set(ids[keep].ravel())),
                             curves=curves,contrasts=contrasts)
    return summary, records


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    for v in ("tapes","models","summary","receipts"):
        p.add_argument(v,type=Path)
    a=p.parse_args()
    events, receipt=analyze(a.tapes,a.models)
    for z,out in ((events,a.summary),(receipt,a.receipts)):
        out.write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+"\n")
