"""Summarize residential forecasts by a fit-defined revision regime."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from analyze import summarize
from data import tape_digest
from reference import group_weights, interval, load, logloss
from train import AGES, ARMS, SEEDS, digest


def contrast(z, baseline, alternate, y, q):
    delta = logloss(z[baseline],y) - logloss(z[alternate],y)
    avg = interval(delta.mean(0),q)
    seed = (delta @ group_weights(q)).tolist()
    half = 2.7764451052 * stdev(seed) / len(seed)**.5
    return dict(avg, seed=seed, seed_95=[mean(seed)-half,mean(seed)+half])


def evaluate(tapes, models):
    synth = {}
    ledgers = []
    held = [load(tapes,"test",i) for i in range(4)]
    train_pins = [tape_digest(load(tapes,"train",i)) for i in range(4)]
    held_pins = [tape_digest(x) for x in held]
    for seed in SEEDS:
        score = {}
        for fold in range(4):
            p = models/f"{fold}-{seed}"
            f = json.loads((p/"fit.json").read_bytes())
            h = json.loads((p/"held.json").read_bytes())
            assert (f["fold"],f["seed"],f["tape"],f["exposure"]) == (fold,seed,train_pins[fold],24576)
            assert {v["parameters"] for v in f["arms"].values()} == {1182}
            assert len({v["initial"] for v in f["arms"].values()}) == 1
            assert h["tape"]==held_pins[fold] and h["fit"]==digest(p/"fit.json")
            assert h["predictions"]==digest(p/"held.npz")
            with np.load(p/"held.npz",allow_pickle=False) as x:
                for k in x.files:
                    score.setdefault(k,[]).append(x[k])
            ledgers.append({"fit":f,"held":h})
        for k,v in score.items():
            synth.setdefault(k,[]).append(np.concatenate(v))
    synth = {k:np.stack(v) for k,v in synth.items()}
    y,q,shock,width,ids = [np.concatenate([x[k] for x in held])
                            for k in ("labels","q","shock","cap","sources")]
    y = y[:,0]
    covid = np.isin(q,[8081,8082])
    masks = dict(all=np.ones(len(q),bool),shock=shock,ordinary=~shock,
                 covid=covid,shock_excluding_covid=shock&~covid)
    result = {}
    for key,take in masks.items():
        qt,yt = q[take],y[take]
        scores = {k:v[:,take] for k,v in synth.items()}
        curves = {arm:{str(age):summarize(scores[f"{arm}:{age}"],yt,qt) for age in AGES}
                   for arm in ARMS}
        pairs = {arm:contrast(scores,f"{arm}:256","adaptive:256",yt,qt)
                 for arm in ARMS if arm!="adaptive"}
        pairs["frozen_override"] = contrast(scores,"adaptive_override:256","adaptive:256",yt,qt)
        result[key]=dict(rows=int(take.sum()),quarters=len(set(qt)),ids=len(set(ids[take].ravel())),
                         cap_quantiles=np.quantile(width[take],[.05,.50,.95]).tolist(),
                         curves=curves,contrasts=pairs,
                         override=summarize(scores["adaptive_override:256"],yt,qt))
    result["primary_decisions"] = {arm:result["shock"]["contrasts"][arm]["nll_gain"]>=.01 and
                                   result["shock"]["contrasts"][arm]["four_quarter_block_95"][0]>0
                                   for arm in ARMS if arm!="adaptive"}
    return result,ledgers


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    for n in ("tapes","models","summary","receipts"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    out= evaluate(a.tapes,a.models)
    for path,data in zip((a.summary,a.receipts),out,strict=True):
        path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
