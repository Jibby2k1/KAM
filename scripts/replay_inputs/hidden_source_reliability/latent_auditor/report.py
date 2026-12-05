"""Recompute paired learning and causal checks from sealed receipts."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev
import gzip
import json

import numpy as np


SEEDS = (661337, 661343, 661361, 661373, 661387)
ARMS = ("direct", "signed", "explicit")
AGES = ("0","16","64","192","384","640")
PANELS = ("paired","separate","correlated")


def pair(x):
    xs = list(map(float,x))
    a = mean(xs)
    b = 2.7764451052 * stdev(xs) / len(xs)**.5
    return {"mean":a,"seed_95_interval":[a-b,a+b],"by_seed":xs}


def read(root, seed):
    p = root / str(seed)
    f = (p/"fit.safe.json").read_bytes()
    return {"fit":json.loads(f),"held":json.loads((p/"held.safe.json").read_bytes()),
            "fit_receipt_sha256":sha256(f).hexdigest()}


def verify(row):
    assert [v["fit"]["seed"] for v in row] == [v["held"]["seed"] for v in row] == list(SEEDS)
    assert len({v["fit"]["fit_sha256"] for v in row})==5
    known = row[0]["held"]
    assert set(known["panel_hashes"])==set(PANELS)
    assert len(set(known["panel_hashes"].values()))==3
    assert not set(known["panel_hashes"].values()) & {v["fit"]["fit_sha256"] for v in row}
    for v in row:
        f,h = v["fit"],v["held"]
        assert f["targets"]==f["auxiliary"]==1228800 and h["receipt_sha256"]==v["fit_receipt_sha256"]
        assert h["panel_hashes"]==known["panel_hashes"] and h["exact"]==known["exact"] and h["exact_edit"]==known["exact_edit"]
        assert len({z["initial"] for z in f["arms"].values()})==1
        assert set(f["arms"])==set(h["tracks"])==set(ARMS)
        for arm in ARMS:
            assert f["arms"][arm]["params"]==581 and set(f["arms"][arm]["ages"])==set(h["tracks"][arm])==set(AGES)
            for z,record in h["tracks"][arm].items():
                assert set(record["panels"])==set(PANELS)
                for p,s in record["panels"].items():
                    assert len(s["per_history_regret"])==2592
                    assert abs(mean(s["per_history_regret"])-s["fact_regret"])<1e-12
                    if z=="0":
                        assert s==h["tracks"]["signed"]["0"]["panels"][p]
                if arm=="explicit":
                    assert record["edit"]["wrong_source"]==0.


def summarize(items):
    verify(items)
    held = [q["held"] for q in items]
    track = {}
    keys = ("fact_regret","fact_sampled_nll","audit_brier","audit_accuracy","audit_mae_oracle")
    for arm in ARMS:
        curve = {}
        for z in AGES:
            r = [v["tracks"][arm][z] for v in held]
            observed = {p:{k:pair(a["panels"][p][k] for a in r) for k in keys} for p in PANELS}
            e = [a["edit"] for a in r]
            interventions = {k:pair(v[k] for v in e) for k in e[0] if k!="fact_edit"}
            interventions["fact_edit"]=[pair(v["fact_edit"][k] for v in e) for k in range(5)]
            curve[z]={"panels":observed,"edit":interventions}
        track[arm]=curve

    final = {}
    rng = np.random.default_rng(811441)
    for p in PANELS:
        a = np.asarray([v["tracks"]["explicit"]["640"]["panels"][p]["per_history_regret"] for v in held])
        final[p] = {}
        for arm in ("signed","direct"):
            b = np.asarray([v["tracks"][arm]["640"]["panels"][p]["per_history_regret"] for v in held])
            delta = b-a
            card = pair(delta.mean(1))
            by_history = delta.mean(0)
            ix = rng.integers(len(by_history),size=(10000,len(by_history)))
            card["fixed_seed_history_95_interval"] = np.quantile(by_history[ix].mean(1),[.025,.975]).tolist()
            final[p][arm] = card

    def lane_delta(a, field):
        x=track[a]["640"]["panels"]
        return pair(b-c for b,c in zip(x["separate"][field]["by_seed"],x["paired"][field]["by_seed"],strict=True))

    fact = final["paired"]["signed"]
    passed = fact["mean"]>=.001 and min(fact["by_seed"])>0 and fact["seed_95_interval"][0]>0
    return {"track":track,"versus_explicit":final,"fact_gate_pass":passed,
            "lane_brier":{a:lane_delta(a,"audit_brier") for a in ARMS},
            "lane_fact":{a:lane_delta(a,"fact_sampled_nll") for a in ARMS},
            "exact":held[0]["exact"],"exact_edit":held[0]["exact_edit"],"panel_hashes":held[0]["panel_hashes"]}


if __name__=="__main__":
    q=ArgumentParser(description=__doc__)
    q.add_argument("receipts",type=Path)
    q.add_argument("out",type=Path)
    q.add_argument("--archive",type=Path)
    a=q.parse_args()
    data=json.loads(gzip.decompress(a.receipts.read_bytes())) if a.receipts.is_file() else [read(a.receipts,s) for s in SEEDS]
    a.out.write_text(json.dumps(summarize(data),sort_keys=True,allow_nan=False)+"\n")
    if a.archive:
        a.archive.write_bytes(gzip.compress((json.dumps(data,sort_keys=True,allow_nan=False)+"\n").encode(),mtime=0))
