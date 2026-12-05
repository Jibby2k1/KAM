"""Seal dev-only threshold selection, then score all locked held checkpoints."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from analyze import summarize
from data import tape_digest
from reference import group_weights, interval, load, logloss
from switch_train import AGES, CANDIDATES, CONTROLS, SEEDS, digest


def write(path,data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")


def gather(root,role):
    tapes = [load(root/"tapes",role,i) for i in range(4)]
    train = [tape_digest(load(root/"tapes","train",i)) for i in range(4)]
    pins = [tape_digest(d) for d in tapes]
    rows, items, fits = {}, [], {}
    for seed in SEEDS:
        pred = {}
        for fold in range(4):
            key = f"{fold}-{seed}"
            p = root/"models"/key
            f = json.loads((p/"fit.json").read_bytes())
            r = json.loads((p/f"{role}.json").read_bytes())
            assert (f["fold"],f["seed"],f["tape"],f["exposure"]) == (fold,seed,train[fold],24576)
            assert {v["parameters"] for v in f["arms"].values()} == {1182}
            assert len({v["initial"] for v in f["arms"].values()})==1
            assert r["tape"]==pins[fold] and r["fit"]==digest(p/"fit.json")
            assert r["predictions"]==digest(p/f"{role}.npz")
            fits[key]=r["fit"]
            items.append({"fit":f,role:r})
            with np.load(p/f"{role}.npz",allow_pickle=False) as z:
                for label in z.files:
                    pred.setdefault(label,[]).append(z[label])
        for k,v in pred.items():
            rows.setdefault(k,[]).append(np.concatenate(v))
    return {k:np.stack(v) for k,v in rows.items()}, tapes, items, fits


def select(root):
    rows, tapes, ledger, fits = gather(root,"dev")
    q,y = (np.concatenate([d[k] for d in tapes]) for k in ("q","labels"))
    w = group_weights(q)
    objective = {a:float((logloss(rows[f"{a}:256"],y[:,0])@w).mean()) for a in CANDIDATES}
    winner = min(CANDIDATES,key=lambda a:(objective[a],-int(a[6:])))
    selected_cutoffs = {str(z["fit"]["fold"]):z["fit"]["arms"][winner]["threshold"] for z in ledger}
    write(root/"selection.json",dict(selected=winner,selected_cutoffs=selected_cutoffs,
                                    dev_nll=objective, fits=fits, dev_receipts=ledger))


def compare(values, reference, treatment, y, q):
    d = logloss(values[reference],y) - logloss(values[treatment],y)
    result = interval(d.mean(0),q)
    seeds = (d @ group_weights(q)).tolist()
    width = 2.7764451052*stdev(seeds)/len(seeds)**.5
    return dict(result, seed=seeds, seed_95_fixed_quarters=[mean(seeds)-width,mean(seeds)+width])


def report(root):
    lock = json.loads((root/"selection.json").read_bytes())
    rows, tapes, receipts, fits = gather(root,"test")
    assert fits==lock["fits"]
    q,y,shock,ids = [np.concatenate([d[k] for d in tapes]) for k in ("q","labels","shock","sources")]
    y=y[:,0]
    routed=rows["routed"][0]
    assert np.all(rows["routed"]==routed)
    expected = np.concatenate([4*np.abs(data["signed"]).max(1)>=lock["selected_cutoffs"][str(fold)]
                               for fold,data in enumerate(tapes)])
    np.testing.assert_array_equal(routed,expected)
    covid=np.isin(q,[8081,8082])
    masks = dict(all=np.ones(len(q),bool),shock=shock,ordinary=~shock,covid=covid,
                 shock_excluding_covid=shock&~covid)
    results={}
    for key,mask in masks.items():
        qt,yt=q[mask],y[mask]
        values={k:v[:,mask] for k,v in rows.items() if k!="routed"}
        w=group_weights(qt)
        curves={arm:{str(age):summarize(values[f"{arm}:{age}"],yt,qt) for age in AGES}
                for arm in (*CONTROLS,"gate")}
        contrasts={arm:compare(values,f"{arm}:256","gate:256",yt,qt) for arm in (*CONTROLS,"cap","bypass")}
        results[key]=dict(rows=int(mask.sum()),quarter_count=len(set(qt)),ids=len(set(ids[mask].ravel())),
                          activated=int(routed[mask].sum()),quarter_weighted_activation=float(w@routed[mask]),
                          curves=curves,contrasts=contrasts,
                          interventions={a:summarize(values[f"{a}:256"],yt,qt) for a in ("cap","bypass")})
    results["primary"] = {part:results[part]["contrasts"][base]["four_quarter_block_95"][0]>-.01
                          for part,base in (("shock","adaptive"),("ordinary","signed"))}
    write(root/"summary.json",results)
    write(root/"held-receipts.json",receipts)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("select","report"))
    p.add_argument("root",type=Path)
    a=p.parse_args()
    (select if a.phase=="select" else report)(a.root)
