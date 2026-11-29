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
MIXED_PROTOCOL = "kam-mixed-evidence-batched-serving-v1"
BATCHES = (4, 8)
MODES = ("single", "mirror-batched", "gated")
MIXED_MODES = ("mirror-batched", "protected-swapped", "flash-swapped")


def replay_group(group, archive, offset, threshold, policy, alternate=None):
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
        expected_extra = policy == "mirror-batched" or (policy != "single" and abs(observed) <= threshold)
        if expected_extra and alternate is not None:
            alternate_scores, offset_swap, scale_swap, scale_first = alternate
            swapped = (alternate_scores[q, 1-first] - offset_swap) / scale_swap
            delta = observed / scale_first - swapped
            expected = delta if first == 1 else -delta
        else:
            expected = archive[q, 1] - archive[q, 0] if expected_extra else observed
        target = expected if expected_extra or first == 1 else -expected
        got = decision if extra or first == 1 else -decision
        agreement += int(np.sign(target) == np.sign(got))
        route_agreement += int(extra == expected_extra)
    return {"request_medians_ms": np.median(request, axis=0).tolist(), "group_median_ms": float(np.median(wall)),
            "incremental_peak_bytes": int(peak.max()), "decisions_agree": agreement, "gate_choices_agree": route_agreement,
            "second_passes": sum(flags)}


def summarize(work, *, mixed=False):
    fixture = work / "replication-manifest.json"
    calibration = work / "second-pass-calibration.json"
    spec, frozen = map(read, (fixture, calibration))
    sample = [[q, order] for q, order in choose(spec["questions"])]
    per_run, hashes = {}, {}
    protocol, modes, arms = (MIXED_PROTOCOL, MIXED_MODES, ("protected",)) if mixed else (PROTOCOL, MODES, ("flash", "protected"))
    scales_path = work / "cross-runtime-scales.json"
    scales = read(scales_path) if mixed else None
    for seed, arm in (run for run in RUNS if run[1] in arms):
        core_path = work / f"eval-{seed}-{arm}-evidence.json"
        core = read(core_path)
        scores = {(r["id"], r["expected"]): r["margin"]
                  for r in core["outcomes"][str(WIDTH)][arm]["fresh_hotpot"]}
        name = f"mixed-batched-serving-{seed}" if mixed else f"batched-serving-{seed}-{arm}"
        path = work / f"{name}.json"
        raw = read(path)
        assert (raw["protocol"], raw["seed"], raw["arm"], raw["width"]) == (protocol, seed, arm, WIDTH)
        assert (raw["gpu"], raw["adapter_sha256"]) == (core["gpu"], core["updated_adapter_sha256"])
        assert (raw["core_eval_sha256"], raw["fixture_sha256"], raw["calibration_sha256"]) == tuple(map(digest, (core_path, fixture, calibration)))
        config = frozen["offsets"][str(WIDTH)][f"{arm}-evidence_{arm}"]
        j = SEEDS.index(seed)
        assert raw["offset"] == config["offsets_by_seed"][j]
        assert raw["threshold"] == config["margin_thresholds_by_seed"]["0.25"][j]
        alternate = {}
        if mixed:
            assert raw["scales_sha256"] == digest(scales_path)
            for runtime in ("flash", "protected"):
                offset = frozen["offsets"][str(WIDTH)][f"protected-evidence_{runtime}"]["offsets_by_seed"][j]
                scale = scales["scales_by_seed"][runtime][j]
                assert raw["runtime_stats"][runtime] == [offset, scale] and scale > 0
                alt_scores = {(r["id"], r["expected"]): r["margin"] for r in core["outcomes"][str(WIDTH)][runtime]["fresh_hotpot"]}
                alternate[f"{runtime}-swapped"] = (alt_scores, offset, scale, scales["scales_by_seed"]["protected"][j])
        per_batch = {}
        for size in BATCHES:
            groups = raw["observations"][str(size)]
            assert [g["questions"] for g in groups] == [sample[i:i+size] for i in range(0, len(sample), size)]
            assert all(set(group["modes"]) == set(modes) for group in groups)
            if mixed:
                assert all(g["modes"]["flash-swapped"]["gate_taken"] == g["modes"]["protected-swapped"]["gate_taken"] for g in groups)
            per_batch[str(size)] = {m: [replay_group(g, scores, raw["offset"], raw["threshold"], m, alternate.get(m))
                                       for g in groups] for m in modes}
        per_run[f"{seed}-{arm}"] = per_batch
        hashes[path.stem] = digest(path)
    aggregate = {}
    for arm in arms:
        results = {}
        for size in map(str, BATCHES):
            rows = {}
            for mode in modes:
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
    result = {"protocol": protocol, "raw_sha256": hashes, "fixture_sha256": digest(fixture),
              "calibration_sha256": digest(calibration), "aggregate": aggregate, "per_run": per_run}
    if mixed:
        result["scales_sha256"] = digest(scales_path)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mixed", action="store_true")
    a = p.parse_args()
    write_json(a.output, summarize(a.work, mixed=a.mixed))
