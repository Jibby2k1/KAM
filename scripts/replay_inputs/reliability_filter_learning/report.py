"""Verify paired filter fit receipts and summarize held predictions."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev
import gzip
import json

import numpy as np


SEEDS = (83113, 83117, 83131, 83137, 83143)
AGES = ("0", "16", "64", "128", "256", "512")
ARMS = ("product", "additive", "gru")
PANELS = ("seen", "crossed", "shifted")


def read(path):
    return json.loads(path.read_bytes())


def load(path):
    if path.is_file():
        return json.loads(gzip.decompress(path.read_bytes()))
    return [{"fit": read(path / str(s) / "fit.safe.json"),
             "held": read(path / str(s) / "held.safe.json"),
             "fit_receipt_sha256": sha256((path / str(s) / "fit.safe.json").read_bytes()).hexdigest()}
            for s in SEEDS]


def verify(rows):
    assert [a["fit"]["seed"] for a in rows] == [a["held"]["seed"] for a in rows] == list(SEEDS)
    assert len({a["fit"]["train_sha256"] for a in rows}) == len(SEEDS)
    assert all(a["held"]["panel_sha256"] == rows[0]["held"]["panel_sha256"] for a in rows)
    assert len(set(rows[0]["held"]["panel_sha256"].values())) == len(PANELS)
    assert not {a["fit"]["train_sha256"] for a in rows} & set(rows[0]["held"]["panel_sha256"].values())
    assert all(a["held"]["selected_forgetting"] == rows[0]["held"]["selected_forgetting"] for a in rows)
    for entry in rows:
        fit, held = (entry[k] for k in ("fit", "held"))
        assert fit["targets"] == 1179648 and fit["train_steps"] == 512 and fit["rows"] == 49152
        assert held["fit_sha256"] == entry["fit_receipt_sha256"]
        assert set(fit["arms"]) == set(held["results"]) == set(ARMS)
        for arm in ARMS:
            assert tuple(str(a["step"]) for a in fit["arms"][arm]["trajectory"]) == AGES
            assert fit["arms"][arm]["parameters"] == (20 if arm == "gru" else 7)
            points = held["results"][arm]
            assert set(points) == set(AGES)
            for age, record in points.items():
                assert set(record["native"]["panels"]) == set(PANELS)
                assert len(record["native"]["edit"]["by_history_at_edit"]) == 1024
                for role, metric in record["native"]["panels"].items():
                    assert len(metric["by_history_regret"]) == 1728
                    assert abs(mean(metric["by_history_regret"]) - metric["regret"]) < 1e-12
                    assert metric["regret"] >= -1e-12
                if arm == "gru":
                    assert "drop" not in record
                else:
                    assert set(record["drop"]["panels"]) == set(record["only"]["panels"]) == {"crossed"}
                if age == "0":
                    assert record["native"]["edit"]["mean_response_by_lag"] == [0.] * 5
                    assert record["native"]["panels"] == held["results"]["product"]["0"]["native"]["panels"]
                if age in ("0", "64", "512"):
                    assert set(record["geometry"]) == {"prior_oracle", "next_fitted", "next_oracle", "new_reliability"}


def stats(values):
    average = mean(values)
    half = 2.7764451052 * stdev(values) / len(values)**.5
    return {"mean": average, "by_seed": list(values), "seed_95_interval": [average - half, average + half]}


def bootstrap(values, rng):
    n = len(values)
    bag = rng.integers(0, n, (10000, n))
    return np.quantile(np.asarray(values)[bag].mean(1), [.025, .975]).tolist()


def summary(rows):
    held = [r["held"] for r in rows]
    trajectory = {}
    for arm in ARMS:
        points = {}
        for z in AGES:
            endpoints = [item["results"][arm][z] for item in held]
            modes = {}
            for mode in ("native",) if arm == "gru" else ("native", "drop", "only"):
                x = [e[mode] for e in endpoints]
                modes[mode] = {"regret": {r: stats([v["panels"][r]["regret"] for v in x])
                                          for r in x[0]["panels"]},
                               "edit": [stats([v["edit"]["mean_response_by_lag"][k] for v in x])
                                        for k in range(5)],
                               "opposite": stats([v["edit"]["opposite_fraction_at_edit"] for v in x])}
            if "geometry" in endpoints[0]:
                modes["geometry"] = {"prior_oracle": endpoints[0]["geometry"]["prior_oracle"],
                                     "new_reliability": endpoints[0]["geometry"]["new_reliability"],
                                     "next_oracle": endpoints[0]["geometry"]["next_oracle"],
                                     "next_fitted": np.asarray([r["geometry"]["next_fitted"] for r in endpoints]).mean(0).tolist()}
            points[z] = modes
        trajectory[arm] = points

    rng = np.random.default_rng(930531)
    paired = {}
    for role in PANELS:
        current = {}
        for other in ("additive", "gru"):
            def loss(r, a):
                return np.asarray(r["results"][a]["512"]["native"]["panels"][role]["by_history_regret"])
            delta = np.stack([loss(r, other) - loss(r, "product") for r in held])
            contrasts = stats(delta.mean(1).tolist())
            contrasts["fixed_seed_history_95_interval"] = bootstrap(delta.mean(0), rng)
            current[f"{other}_minus_product"] = contrasts
        paired[role] = current
    primary = paired["crossed"]["additive_minus_product"]
    competent = trajectory["product"]["512"]["native"]["regret"]["crossed"]["mean"] <= .01
    pass_gate = primary["mean"] >= .01 and min(primary["by_seed"]) > 0 and primary["seed_95_interval"][0] > 0
    control = held[0]["control"]
    appendix = {w: {r: x["regret"] for r, x in p.items()} for w, p in control.items()}
    return {"trajectory": trajectory, "paired_final": paired, "control_regret": appendix,
            "selected_forgetting": held[0]["selected_forgetting"],
            "oracle_edit": held[0]["oracle_edit"]["mean_response_by_lag"],
            "primary_pass": pass_gate, "oracle_competence_pass": competent,
            "panel_sha256": held[0]["panel_sha256"]}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    data = load(a.source)
    verify(data)
    a.output.write_text(json.dumps(summary(data), sort_keys=True, allow_nan=False) + "\n")
    if a.archive:
        a.archive.write_bytes(gzip.compress((json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode(), mtime=0))
