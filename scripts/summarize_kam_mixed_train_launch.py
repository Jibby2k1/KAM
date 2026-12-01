#!/usr/bin/env python3
"""Report the paired training launch audit with numerical agreement checks."""

import argparse
from pathlib import Path
from statistics import median

from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from profile_kam_mixed_train_launch import CASES, PROTOCOL, SEEDS, STEPS, WARMUP, file_hash


def summarize(work, output):
    manifest = work/"manifest.json"
    sig = file_hash(manifest)
    p = read(manifest)
    assert p["protocol"] == PROTOCOL
    info, hashes, gpus, versions = [], {}, set(), set()
    for seed in SEEDS:
        path = work/f"ld-mixed-launch-{seed}.json"
        row = read(path)
        assert (row["protocol"], row["seed"], row["manifest_sha256"]) == (PROTOCOL, seed, sig)
        for arm, cases in CASES.items():
            assert set(row["measurements"][arm]) == set(cases)
            for v in row["measurements"][arm].values():
                assert v["optimizer_step_count"] == STEPS and v["timed_updates"] == STEPS-WARMUP
        info.append(row["measurements"])
        hashes[path.stem] = file_hash(path)
        gpus.add(row["gpu"])
        versions.add(row["torch"])
    assert len(gpus) == len(versions) == 1

    def time(row, arm, case):
        return row[arm][case]["seconds_including_queued_kernels"]/(STEPS-WARMUP)

    metrics = {
        "checked_eager_K1_over_T1": [time(r,"K1","checked-eager")/time(r,"T1","eager") for r in info],
        "eager_K1_over_T1": [time(r,"K1","eager")/time(r,"T1","eager") for r in info],
        "graph_K1_over_T1": [time(r,"K1","graph")/time(r,"T1","graph") for r in info],
        "eager_checks_fraction_of_K1_time": [
            1.-time(r,"K1","eager")/time(r,"K1","checked-eager") for r in info
        ],
        "K1_graph_fractional_time_saved": [1.-time(r,"K1","graph")/time(r,"K1","eager") for r in info],
        "T1_graph_fractional_time_saved": [1.-time(r,"T1","graph")/time(r,"T1","eager") for r in info],
    }
    decisions = {a: {c: all(r[a][c]["quality_equivalent"] for r in info) for c in cases}
                 for a,cases in CASES.items()}
    write_json(output, {
        "protocol": PROTOCOL+"-summary", "manifest_sha256": sig, "raw_sha256": hashes,
        "gpu": next(iter(gpus)), "torch": next(iter(versions)), "all_fidelity_gates": decisions,
        "paired_metrics": {k: {"median": median(v), "seeds": v} for k,v in metrics.items()},
        "milliseconds_per_update": {a: {c: [1000.*time(r,a,c) for r in info] for c in cases}
                                    for a,cases in CASES.items()},
        "source_timings": info,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    summarize(a.work, a.output)
