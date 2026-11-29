#!/usr/bin/env python3
"""Replay matched request latency, throughput and decision parity for arrival groups."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_evidence_second_pass_protocol import RUNS, WIDTH, choose
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-evidence-batched-serving-v1"
BATCHES = (4, 8)
MODES = ("single", "mirror-batched", "gated")


def replay_group(group, archive, offset, threshold, policy):
    questions = group["questions"]
    row = group["modes"][policy]
    wall = np.asarray(row["wall_ms"])
    request = np.asarray(row["request_ms"])
    peak = np.asarray(row["incremental_peak_bytes"])
    size = len(questions)
    assert wall.shape == peak.shape == (3,) and request.shape == (3, size)
    assert np.isfinite(wall).all() and np.isfinite(request).all()
    assert (request > 0.).all() and (request <= wall[:, None]).all() and (peak > 0).all()
    flags, scores = row["gate_taken"], row["decision"]
    assert len(flags) == len(scores) == size and np.isfinite(scores).all()
    agreement, route_agreement = 0, 0
    for (q, first), extra, decision in zip(questions, flags, scores, strict=True):
        observed = archive[q, first] - offset
        expected_extra = policy == "mirror-batched" or (policy == "gated" and abs(observed) <= threshold)
        expected = archive[q, 1] - archive[q, 0] if expected_extra else observed
        target = expected if expected_extra or first == 1 else -expected
        got = decision if extra or first == 1 else -decision
        agreement += int(np.sign(target) == np.sign(got))
        route_agreement += int(extra == expected_extra)
    return {"request_medians_ms": np.median(request, axis=0).tolist(), "group_median_ms": float(np.median(wall)),
            "incremental_peak_bytes": int(peak.max()), "decisions_agree": agreement, "gate_choices_agree": route_agreement,
            "second_passes": sum(flags)}


def summarize(work):
    fixture = work / "replication-manifest.json"
    calibration = work / "second-pass-calibration.json"
    spec, frozen = map(read, (fixture, calibration))
    sample = [[q, order] for q, order in choose(spec["questions"])]
    per_run, hashes = {}, {}
    for seed, arm in RUNS:
        core_path = work / f"eval-{seed}-{arm}-evidence.json"
        core = read(core_path)
        scores = {(r["id"], r["expected"]): r["margin"]
                  for r in core["outcomes"][str(WIDTH)][arm]["fresh_hotpot"]}
        path = work / f"batched-serving-{seed}-{arm}.json"
        raw = read(path)
        assert (raw["protocol"], raw["seed"], raw["arm"], raw["width"]) == (PROTOCOL, seed, arm, WIDTH)
        assert (raw["gpu"], raw["adapter_sha256"]) == (core["gpu"], core["updated_adapter_sha256"])
        assert (raw["core_eval_sha256"], raw["fixture_sha256"], raw["calibration_sha256"]) == tuple(map(digest, (core_path, fixture, calibration)))
        config = frozen["offsets"][str(WIDTH)][f"{arm}-evidence_{arm}"]
        j = SEEDS.index(seed)
        assert raw["offset"] == config["offsets_by_seed"][j]
        assert raw["threshold"] == config["margin_thresholds_by_seed"]["0.25"][j]
        per_batch = {}
        for size in BATCHES:
            groups = raw["observations"][str(size)]
            assert [g["questions"] for g in groups] == [sample[i:i+size] for i in range(0, len(sample), size)]
            assert all(set(group["modes"]) == set(MODES) for group in groups)
            per_batch[str(size)] = {m: [replay_group(g, scores, raw["offset"], raw["threshold"], m) for g in groups] for m in MODES}
        per_run[f"{seed}-{arm}"] = per_batch
        hashes[path.stem] = digest(path)
    aggregate = {}
    for arm in ("flash", "protected"):
        results = {}
        for size in map(str, BATCHES):
            rows = {}
            for mode in MODES:
                groups = [r for seed in SEEDS for r in per_run[f"{seed}-{arm}"][size][mode]]
                latencies = [ms for g in groups for ms in g["request_medians_ms"]]
                total = sum(g["group_median_ms"] for g in groups)
                n = len(latencies)
                rows[mode] = {"requests": n, "groups": len(groups), "p50_request_ms": float(np.median(latencies)),
                    "p95_request_ms": float(np.quantile(latencies, .95)), "requests_per_second": n*1000/total,
                    "peak_incremental_bytes": max(g["incremental_peak_bytes"] for g in groups),
                    "forwards_per_request": 1 + sum(g["second_passes"] for g in groups)/n,
                    "decision_agreement": sum(g["decisions_agree"] for g in groups),
                    "gate_agreement": sum(g["gate_choices_agree"] for g in groups)}
            results[size] = rows
        aggregate[arm] = results
    return {"protocol": PROTOCOL, "raw_sha256": hashes, "fixture_sha256": digest(fixture),
            "calibration_sha256": digest(calibration), "aggregate": aggregate, "per_run": per_run}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    write_json(a.output, summarize(a.work))
