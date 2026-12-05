"""Recompute gate decisions and paired seed estimates for neural cache transfer."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import numpy as np

from report import SEEDS, cluster

AGES = ("256", "1024", "4096")
MODELS = ("native", "count_gate", "neural_constant", "neural_gate", "rotated")


def verify_transfer(cells, parts):
    expected = {"fresh": 262144, "test": 393216}
    assert parts["sources"]["validation"]["targets"] == 393216
    for role, n in expected.items():
        assert parts["sources"][role]["targets"] == n
    for cell in cells.values():
        for z in AGES:
            trials = [x[z] for x in cell]
            for r in trials:
                assert r["constant"] in (0., .03125, .0625, .125, .25, .5, .75)
                assert len(r["weights"]) == 25 and r["weights"][0] == 0.
            for role, n in expected.items():
                groups = [x["metrics"][role] for x in trials]
                assert sum(groups[0]["all"]["targets"]) == n
                for k, v in groups[0].items():
                    assert all(g[k]["targets"] == v["targets"] for g in groups)
                    assert all(tuple(sorted(g[k]["loss"])) == tuple(sorted(MODELS)) for g in groups)


def summarize(rows):
    source = rows[0]["panels"]
    assert all(r["panels"] == source for r in rows)
    assert [r["seed"] for r in rows] == [int(s) for s in SEEDS]
    cells = {k: [r["cells"][k] for r in rows] for k in rows[0]["cells"]}
    verify_transfer(cells, source)
    draw = {}
    rng = np.random.default_rng(231982)
    for role in ("fresh", "test"):
        count = source["sources"][role]["articles"]
        draw[role] = rng.integers(0, count, (10000, count))
    out = {}
    for name, records in cells.items():
        ages = {}
        for z in AGES:
            stages = [fit[z] for fit in records]
            by_role = {}
            for role in ("fresh", "test"):
                by_slice = {}
                for part in ("all", "cache_active", "supported", "unsupported", "other"):
                    sample = [r["metrics"][role][part] for r in stages]
                    n = sample[0]["targets"]
                    def get(k):
                        return np.asarray([v["loss"][k] for v in sample])
                    native = get("native")
                    adjusted = get("neural_gate")
                    models = {k: cluster(get(k), n, draw[role]) for k in MODELS}
                    estimates = {k: cluster(native - get(k), n, draw[role]) for k in MODELS if k != "native"}
                    extra = {k: cluster(get(k) - adjusted, n, draw[role]) for k in ("count_gate", "neural_constant", "rotated")}
                    by_slice[part] = {"nll": models, "gain_from_native": estimates, "adjusted_versus": extra}
                by_role[role] = by_slice
            ages[z] = {"panel": by_role, "constant_by_seed": [s["constant"] for s in stages],
                       "weights_by_seed": [s["weights"] for s in stages]}
        out[name] = ages
    primary = out["local6/dot"]["4096"]["panel"]["fresh"]["all"]
    gain = primary["gain_from_native"]["neural_gate"]
    passed = (gain["mean"] >= .005 and gain["seed_95_interval"][0] > 0
              and min(gain["by_seed"]) > 0 and primary["adjusted_versus"]["rotated"]["mean"] > 0)
    return {"cells": out, "panels": source, "pass": passed}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    if a.source.is_file():
        receipts = json.loads(gzip.decompress(a.source.read_bytes()))
    else:
        receipts = [json.loads((a.source / f"{s}.safe.json").read_text()) for s in SEEDS]
    a.output.write_text(json.dumps(summarize(receipts), sort_keys=True, allow_nan=False) + "\n")
    if a.archive:
        a.archive.write_bytes(gzip.compress((json.dumps(receipts, sort_keys=True, allow_nan=False) + "\n").encode(), mtime=0))
