#!/usr/bin/env python3
"""Replay live comparisons of one protected pass and an optional Flash fallback."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_evidence_second_pass_protocol import WIDTH, choose
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-cross-runtime-second-pass-latency-v1"
MODES = ("protected-swapped", "flash-swapped", "mirror-batched")


def summarize(work):
    fixture, config, mixed = (work / name for name in (
        "replication-manifest.json", "second-pass-calibration.json", "cross-runtime-scales.json"))
    expected = choose(read(fixture)["questions"])
    assert len(expected) == len({question for question, _ in expected}) == 32
    core_calibration, frozen = read(config), read(mixed)
    setup = core_calibration["offsets"][str(WIDTH)]
    measurements, hashes, per_seed = {m: [] for m in MODES}, {}, {}
    for idx, seed in enumerate(SEEDS):
        path = work / f"cross-runtime-timing-{seed}.json"
        core_path = work / f"eval-{seed}-protected-evidence.json"
        raw = read(path)
        assert raw["protocol"] == PROTOCOL and raw["seed"] == seed
        assert raw["core_eval_sha256"] == digest(core_path)
        base = read(core_path)
        assert raw["adapter_sha256"] == base["updated_adapter_sha256"] and raw["gpu"] == base["gpu"]
        assert (raw["fixture_sha256"], raw["calibration_sha256"], raw["scales_sha256"]) == tuple(
            map(digest, (fixture, config, mixed)))
        assert raw["threshold"] == setup["protected-evidence_protected"]["margin_thresholds_by_seed"]["0.25"][idx]
        for mode in ("flash", "protected"):
            assert raw["offset"][mode] == setup[f"protected-evidence_{mode}"]["offsets_by_seed"][idx]
            assert raw["scale"][mode] == frozen["scales_by_seed"][mode][idx] > 0
        observations = raw["observations"]
        assert [(r["id"], r["first"]) for r in observations] == expected
        for obs in observations:
            policy = obs["policies"]
            assert set(policy) == set(MODES)
            assert policy["flash-swapped"]["gate"] == policy["protected-swapped"]["gate"]
            assert policy["mirror-batched"]["gate"]
        seed_rows = {m: [r["policies"][m] for r in observations] for m in MODES}
        per_seed[str(seed)] = {m: metrics(rows) for m, rows in seed_rows.items()}
        for mode, rows in seed_rows.items():
            measurements[mode].extend(rows)
        hashes[path.stem] = digest(path)
    pooled = {m: metrics(rows) for m, rows in measurements.items()}
    size_keys = ("p50_ms", "mean_ms", "p95_ms")
    contrasts = {f"flash-swapped_vs_{ref}": {k: pooled["flash-swapped"][k]/pooled[ref][k]-1 for k in size_keys}
                 for ref in ("protected-swapped", "mirror-batched")}
    return {"protocol": PROTOCOL, "raw_sha256": hashes, "fixture_sha256": digest(fixture),
            "calibration_sha256": digest(config), "scales_sha256": digest(mixed), "pooled": pooled,
            "by_seed": per_seed, "relative_latency": contrasts}


def metrics(rows):
    wall = np.array([r["wall_ms"] for r in rows])
    assert wall.shape == (len(rows), 3) and np.isfinite(wall).all() and (wall > 0).all()
    medians = np.median(wall, axis=1)
    return {"requests": len(rows), "p50_ms": float(np.median(medians)), "mean_ms": float(medians.mean()),
            "p95_ms": float(np.quantile(medians, .95)), "second_pass_fraction": float(np.mean([r["gate"] for r in rows])),
            "gate_agreements": sum(r["gate"] == r["archive_gate"] for r in rows),
            "sign_agreements": sum(int(np.sign(r["margin"]) == np.sign(r["archive_margin"])) for r in rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
