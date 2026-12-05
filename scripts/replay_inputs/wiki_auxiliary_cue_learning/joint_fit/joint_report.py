"""Verify matched and independently sealed pretraining receipts."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import numpy as np

from report import AGES, ARMS, SEEDS, cluster

MODES = ("ordinary", "real", "rotated")
ROLES = ("confirm", "publisher")


def read(p):
    return json.loads(p.read_text())


def load(source):
    if source.is_file():
        return json.loads(gzip.decompress(source.read_bytes()))
    cells = {s: {a: {k: read(source / "rows" / s / a / f"{k}.safe.json") for k in ("fit", "held")}
                 for a in ARMS} for s in SEEDS}
    return {"cells": cells, "confirm": read(source / "confirm.safe.json"),
            "validation": read(source / "panels.safe.json"),
            "training": [read(source / f"part-{i}.safe.json") for i in range(4)]}


def verify(data):
    test, dev, features = (data[k] for k in ("confirm", "validation", "training"))
    tape = test["tape_sha256"]
    assert tape == dev["tape_sha256"] and all(f["tape_sha256"] == tape for f in features)
    assert [f["range"] for f in features] == [[i * 32768, (i + 1) * 32768] for i in range(4)]
    assert test["article_components"] == 128 and test["excluded_ordinary_components"] >= 128
    assert test["shape"] == [2048, 128]
    assert dev["sources"]["test"]["targets"] == 393216
    cells = data["cells"]
    assert set(cells) == set(SEEDS) and all(set(v) == set(ARMS) for v in cells.values())
    heads = [cells[s]["dot"]["fit"]["order"] for s in SEEDS]
    assert len(set(heads)) == 3
    for s in SEEDS:
        assert cells[s]["kam"]["fit"]["cells"]["ordinary"]["initial_sha256"] == cells[s]["live_qk"]["fit"]["cells"]["ordinary"]["initial_sha256"]
        for a in ARMS:
            fit, held = (cells[s][a][k] for k in ("fit", "held"))
            assert fit["order"] == cells[s]["dot"]["fit"]["order"]
            assert fit["ordinary_targets"] == 16777216 and fit["tape_sha256"] == tape
            assert fit["features"] == [f["wire_sha256"] for f in features]
            assert held["sources"] == {"confirm": test["wire_sha256"], "publisher": dev["sources"]["test"]["sha256"]}
            assert set(fit["cells"]) == set(held["cells"]) == set(MODES)
            assert len({fit["cells"][m]["initial_sha256"] for m in MODES}) == 1
            for m in MODES:
                ck = fit["cells"][m]
                assert ck["parameters"] == (45925 if a == "dot" else 45883)
                assert set(ck["ages"]) == set(held["cells"][m]) == set(AGES)
                clock = [ck["ages"][age]["optimizer_seconds"] for age in AGES]
                assert clock == sorted(clock) and clock[-1] > 0.
                assert held["cells"][m]["0"] == held["cells"]["ordinary"]["0"]
                for age in AGES:
                    gates = ck["ages"][age]["gates"]
                    assert len(gates) == 25 and gates[0] == 0. and min(gates) >= 0. and max(gates) <= .75
                    if age == "0" or m == "ordinary":
                        assert max(gates) == 0.
                    for r in ROLES:
                        row = held["cells"][m][age][r]
                        ref = cells[SEEDS[0]]["dot"]["held"]["cells"]["ordinary"]["0"][r]
                        assert row["all"]["counts"] == ref["all"]["counts"]
                        assert len(row["all"]["counts"]) == (128 if r == "confirm" else dev["sources"]["test"]["articles"])
                        assert sum(row["all"]["counts"]) == (262144 if r == "confirm" else 393216)
                        for key, v in row.items():
                            assert v["counts"] == ref[key]["counts"]
                            assert all(np.isfinite(x).all() for x in v["sums"].values())
                        if m == "ordinary":
                            assert row["all"]["sums"]["correct"] == row["all"]["sums"]["rotated"] == row["all"]["sums"]["native"]


def summarize(data):
    cells = data["cells"]
    output = {}
    rng = np.random.default_rng(221891)
    draw = {r: rng.integers(0, n, (14000, n)) for r, n in (("confirm", 128), ("publisher", data["validation"]["sources"]["test"]["articles"]))}
    for a in ARMS:
        scores = {}
        for age in AGES:
            stage = {}
            for role in ROLES:
                slices = {}
                for b in ("all", "supported", "unsupported", "other"):
                    def rows(m):
                        return [cells[s][a]["held"]["cells"][m][age][role][b] for s in SEEDS]
                    def loss(m, key):
                        return np.asarray([v["sums"][key] for v in rows(m)])
                    n = rows("ordinary")[0]["counts"]
                    stats = {}
                    for mode in MODES:
                        stats[mode] = {k: cluster(loss(mode, k), n, draw[role])
                                       for k in ("native", "correct", "rotated", "count_gate")}
                    adjusted = loss("real", "correct")
                    costs = {"real_vs_ordinary_count_gate": loss("ordinary", "count_gate") - adjusted,
                             "real_vs_ordinary_native": loss("ordinary", "native") - adjusted,
                             "real_vs_rotated_fit": loss("rotated", "rotated") - adjusted,
                             "real_rotation_penalty": loss("real", "rotated") - adjusted,
                             "native_after_joint_delta": loss("real", "native") - loss("ordinary", "native")}
                    slices[b] = {"loss": stats, "comparison": {k: cluster(v, n, draw[role]) for k, v in costs.items()}}
                stage[role] = slices
            age_gates = {m: [cells[s][a]["fit"]["cells"][m]["ages"][age]["gates"] for s in SEEDS] for m in MODES}
            scores[age] = {"held": stage, "gates": age_gates}
        output[a] = scores
    main = output["dot"]["4096"]["held"]["confirm"]["all"]["comparison"]
    head = main["real_vs_ordinary_count_gate"]
    passes = {"primary": head["mean"] >= .003 and min(head["by_seed"]) > 0. and head["seed_95_interval"][0] > 0.,
              "better_than_rotated_fit": main["real_vs_rotated_fit"]["mean"] > 0.,
              "frozen_rotation_penalty": main["real_rotation_penalty"]["mean"] > 0.}
    return {"models": output, "passes": passes, "fixed_count_gate": data["validation"]["count_weights"]}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    result = load(a.source)
    verify(result)
    a.output.write_text(json.dumps(summarize(result), sort_keys=True, allow_nan=False) + "\n")
    if a.archive:
        a.archive.write_bytes(gzip.compress((json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode(), mtime=0))
