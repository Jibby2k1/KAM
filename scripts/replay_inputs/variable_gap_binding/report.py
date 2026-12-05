"""Validate variable-gap receipts and summarize seed-paired effects."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from statistics import mean, stdev

SEEDS = (881431, 881449, 881461)
FRONTS = ("local", "recurrent")
ARCH = ("dot", "kam", "live_qk")
OBJECTIVES = ("answer", "pointer")
AGES = ("0", "64", "256", "1024", "4096")
SHIFTS = ("short", "record_long", "query_long", "both_long")
PANELS = (*SHIFTS, "fresh_fit_role", "iid")
EFFECTS = ("accuracy", "both", "both_wrong", "pointer_top1", "answer_loss", "gold_mass")


def load(path):
    if path.is_file():
        return json.loads(gzip.decompress(path.read_bytes()))
    return {str(s): {f: {role: json.loads((path / str(s) / f / f"{role}.safe.json").read_text())
                        for role in ("fit", "held", "signal")}
                     for f in FRONTS}
            for s in SEEDS}


def validate(data):
    assert set(data) == set(map(str, SEEDS))
    stage = [data[str(s)][f] for s in SEEDS for f in FRONTS]
    assert len({tuple(sorted(p["held"]["panel_hashes"].items())) for p in stage}) == 1
    assert len({p["signal"]["panel"] for p in stage}) == 1
    assert len({p["fit"]["seals"]["train"] for p in stage}) == 3
    assert len({p["fit"]["seals"]["dev"] for p in stage}) == 1
    for s in map(str, SEEDS):
        assert set(data[s]) == set(FRONTS)
        assert data[s]["local"]["fit"]["seals"] == data[s]["recurrent"]["fit"]["seals"]
        for f, receipt in data[s].items():
            fit, held, signal = (receipt[k] for k in ("fit", "held", "signal"))
            assert fit["targets"] == 262144 and fit["steps"] == 4096
            assert fit["train_assignment_counts"] == [8192] * 16
            assert held["pairs"] == {**dict.fromkeys((*SHIFTS, "fresh_fit_role"), 1536), "iid": 1024}
            assert len(set(held["panel_hashes"].values())) == len(PANELS)
            for arm in ARCH:
                assert fit["arms"][arm]["answer"]["init_sha256"] == fit["arms"][arm]["pointer"]["init_sha256"]
                params = fit["arms"][arm]["pointer"]["parameters"]
                assert params == (29516 if arm == "dot" else 29474) + (6144 if f == "local" else 6104)
                for mode in OBJECTIVES:
                    assert fit["arms"][arm][mode]["optimizer_seconds"] > 0
                    assert set(fit["arms"][arm][mode]["dev"]) == set(AGES)
                    assert set(held["arms"][arm][mode]) == set(AGES)
                    assert set(signal["arms"][arm][mode]) == set(AGES)
                    for age in AGES:
                        row = held["arms"][arm][mode][age]
                        for label in PANELS:
                            h = row[label]
                            assert abs(2 * h["accuracy"] - 1 - h["both"] + h["both_wrong"]) < 1e-9
                        assert set(row["geometry"]) == set(SHIFTS)
                        for shift, geom in row["geometry"].items():
                            assert abs(geom["find_type_nll"] + geom["within_type_nll"] - geom["address_nll"]) < 1e-8
                            delay = geom["by_delay"]
                            expected = ("7", "8", "9", "10") if shift in ("record_long", "both_long") else ("2", "3", "4", "5", "6")
                            assert set(delay) == set(expected)
                            n = sum(item["inputs"] for item in delay.values())
                            assert n == 2 * held["pairs"][shift]
                            assert abs(sum(item["exact"] * item["inputs"] for item in delay.values()) / n
                                       - row[shift]["pointer_top1"]) < 1e-10
                        if age in ("0", "256", "1024", "4096"):
                            assert set(row["mechanism"]) == {"short", "record_long", "both_long"}
                            for assay in row["mechanism"].values():
                                assert set(assay) == {"native", "donor", "query_patch", "filler_patch",
                                                      "query_delete", "filler_delete", "target_delete", "wrong_delete"}
                        else:
                            assert "mechanism" not in row
                        state = signal["arms"][arm][mode][age]
                        assert state["lag"]["0"]["mean_distance"] == 0.
                        if f == "local":
                            assert state["marker_mean_distance"] == 0.
                            assert all(state["lag"][str(lag)]["mean_distance"] == 0 for lag in range(7, 11))
            for mode in OBJECTIVES:
                assert fit["arms"]["kam"][mode]["init_sha256"] == fit["arms"]["live_qk"][mode]["init_sha256"]


def interval(vals):
    center = mean(vals)
    variance = 4.302652729911275 * stdev(vals) / len(SEEDS)**.5
    return {"mean": center, "low": center - variance, "high": center + variance, "seed_values": vals}


def metric(data, front, arm, objective, panel, key, age="4096"):
    return [data[str(s)][front]["held"]["arms"][arm][objective][age][panel][key] for s in SEEDS]


def delta(x, y):
    return [a-b for a, b in zip(x, y, strict=True)]


def acquisition(data):
    trace = {}
    for f in FRONTS:
        for a in ARCH:
            for obj in OBJECTIVES:
                for panel in SHIFTS:
                    for key in ("pointer_top1", "both"):
                        for threshold in (.50, .75, .90):
                            per_seed = []
                            for seed in SEEDS:
                                row = data[str(seed)][f]["held"]["arms"][a][obj]
                                levels = [row[age][panel][key] for age in AGES]
                                first = next((int(age) for i, age in enumerate(AGES)
                                              if min(levels[i:]) >= threshold), None)
                                per_seed.append(first)
                            trace[f"{f}/{a}/{obj}/{panel}/{key}/{threshold}"] = per_seed
    return trace


def report(data):
    endpoint = {f"{f}/{a}/{o}": {p: {k: interval(metric(data, f, a, o, p, k)) for k in EFFECTS}
                                 for p in PANELS}
                for f in FRONTS for a in ARCH for o in OBJECTIVES}
    recurrence = {f"{a}/{o}": {p: {k: interval(delta(metric(data, "recurrent", a, o, p, k),
                                                      metric(data, "local", a, o, p, k))) for k in EFFECTS}
                                for p in PANELS}
                  for a in ARCH for o in OBJECTIVES}
    silu = {f"{f}/{o}": {p: {k: interval(delta(metric(data, f, "live_qk", o, p, k),
                                               metric(data, f, "kam", o, p, k))) for k in EFFECTS}
                         for p in PANELS}
            for f in FRONTS for o in OBJECTIVES}
    return {"seed_order": SEEDS, "endpoint": endpoint, "recurrent_minus_local": recurrence, "silu_minus_identity": silu,
            "first_sustained_observed_checkpoint": acquisition(data)}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("summary", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    data = load(args.input)
    validate(data)
    args.summary.write_text(json.dumps(report(data), sort_keys=True, allow_nan=False) + "\n")
    if args.archive:
        args.archive.write_bytes(gzip.compress((json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode(), mtime=0))
