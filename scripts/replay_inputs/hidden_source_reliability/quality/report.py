"""Pair quality-aware held predictions and verify oracle and fit receipts."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev
import gzip
import json

import numpy as np

SEEDS = (661337, 661343, 661361, 661373, 661387)
AGES = ("0","32","128","320","640")
ARMS = ("raw","scaled","gru")
LEVELS = ("0.0","0.15","0.3","0.5")


def pair(xs):
    vals = list(xs)
    mid = mean(vals)
    span = 2.7764451052 * stdev(vals) / len(vals)**.5
    return {"mean":mid, "seed_95_interval":[mid-span,mid+span], "by_seed":vals}


def summary(x):
    assert [v["fit"]["seed"] for v in x] == [v["held"]["seed"] for v in x] == list(SEEDS)
    assert len({v["fit"]["fit_sha256"] for v in x}) == 5 and len({v["held"]["panel_sha256"] for v in x}) == 1
    for v in x:
        f, h = v["fit"], v["held"]
        assert h["fit_receipt_sha256"] == v["receipt_sha256"] and f["targets"] == 1228800
        assert f["arms"]["raw"]["initial"] == f["arms"]["scaled"]["initial"] == f["arms"]["gru"]["initial"]
        assert set(f["arms"]) == set(h["results"]) == set(ARMS)
        assert h["misspecified_oracle"] == x[0]["held"]["misspecified_oracle"]
        for arm in ARMS:
            assert f["arms"][arm]["params"] == 498
            assert set(f["arms"][arm]["ages"]) == set(h["results"][arm]) == set(AGES)
            for z in AGES:
                y = h["results"][arm][z]
                assert set(y) == set(LEVELS)
                for w in y.values():
                    assert len(w["row_regret"]) == 2304 and abs(mean(w["row_regret"]) - w["regret"]) < 1e-12
                if arm == "scaled":
                    assert y["0.5"]["erase_delta"] == 0
    out = {}
    for z in AGES:
        out[z] = {a: {p: pair(v["held"]["results"][a][z][p]["regret"] for v in x) for p in LEVELS}
                  for a in ARMS}
    endpoint = {}
    for p in LEVELS:
        row = out["640"]
        endpoint[p] = {a: pair(g-s for g,s in zip(row[a][p]["by_seed"], row["scaled"][p]["by_seed"], strict=True))
                       for a in ("raw","gru")}
    d = pair(mean((a,b)) for a,b in zip(endpoint["0.15"]["raw"]["by_seed"], endpoint["0.3"]["raw"]["by_seed"], strict=True))
    erasures = {a: pair(v["held"]["results"][a]["640"]["0.5"]["erase_delta"] for v in x) for a in ARMS}
    passes = d["mean"] >= .001 and min(d["by_seed"]) > 0 and d["seed_95_interval"][0] > 0
    return {"primary_pass":passes,"primary":d,"trajectory":out,"endpoints":endpoint,
            "noisy_audit_erasure_delta":erasures,
            "misspecified_oracle":x[0]["held"]["misspecified_oracle"], "panel_sha256":x[0]["held"]["panel_sha256"]}


def read(root, seed):
    p = root / str(seed)
    f = (p / "fit.safe.json").read_bytes()
    return {"fit":json.loads(f), "held":json.loads((p / "held.safe.json").read_bytes()),
            "receipt_sha256":sha256(f).hexdigest()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    v = json.loads(gzip.decompress(a.receipts.read_bytes())) if a.receipts.is_file() else [read(a.receipts,s) for s in SEEDS]
    a.output.write_text(json.dumps(summary(v), sort_keys=True, allow_nan=False) + "\n")
    if a.archive:
        a.archive.write_bytes(gzip.compress((json.dumps(v, sort_keys=True, allow_nan=False)+"\n").encode(),mtime=0))
