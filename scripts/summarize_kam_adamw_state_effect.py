#!/usr/bin/env python3
"""Compare restored and fresh AdamW at fixed weights and identical candidates."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_adamw_candidate_ranking import AGES, ARMS, PROTOCOL, SEEDS, TASKS, WIDTHS, interval
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import file_hash
from prepare_kam_qasper_sufficiency import read


def summarize(work, output):
    manifest_path = work/"manifest.json"
    manifest_hash = file_hash(manifest_path)
    lock = read(manifest_path)
    assert lock["protocol"] == PROTOCOL
    rows, pins = {}, {}
    for s in SEEDS:
        for a in ARMS:
            key = f"{a}-{s}"
            path = work/f"ld-adamw-rank-{key}.json"
            r = read(path)
            assert (r["manifest_sha256"], r["seed"], r["arm"], r["protocol"]) == (manifest_hash, s, a, PROTOCOL)
            assert r["fit_receipt_sha256"] == lock["checkpoints"][key]["fit_receipt_sha256"]
            rows[s,a] = r["results"]
            pins[path.stem] = file_hash(path)
    results = {}
    for age in map(str, AGES):
        cases = [[rows[s, a][age] for a in ARMS] for s in SEEDS]
        for width in map(str, WIDTHS):
            raw_selected, uniform, zero = [], [], []
            for group in cases:
                selected_arm, uniform_arm, zero_arm = [], [], []
                for cell in group:
                    selected_windows, uniform_windows = [], []
                    base = cell["untouched_minus_zero_gradient_test_nll"]
                    zero_arm.append(np.asarray(base["historical"][width])-np.asarray(base["fresh"][width]))
                    for batch in cell["windows"]:
                        candidates = batch["candidates"]
                        fixed = [candidates[t] for t in TASKS]
                        deltas = np.asarray([np.asarray(v["historical"]["test_incremental_gain"][width])-
                                             np.asarray(v["fresh"]["test_incremental_gain"][width])
                                             for v in fixed])
                        best = int(np.argmax([v["raw_dot"] for v in fixed]))
                        selected_windows.append(deltas[best])
                        uniform_windows.append(deltas.mean(axis=0))
                    selected_arm.append(selected_windows)
                    uniform_arm.append(uniform_windows)
                raw_selected.append(selected_arm)
                uniform.append(uniform_arm)
                zero.append(zero_arm)
            selected_array, uniform_array = np.asarray(raw_selected), np.asarray(uniform)
            contribution = np.broadcast_to(np.asarray(zero)[:, :, None], selected_array.shape)
            results.setdefault(age,{})[width] = {
                "raw_selected_candidate_incremental": interval(selected_array),
                "uniform_candidate_incremental": interval(uniform_array),
                "raw_selected_candidate_from_untouched": interval(selected_array+contribution),
                "uniform_candidate_from_untouched": interval(uniform_array+contribution),
                "zero_gradient_from_untouched": interval(contribution),
                "mean_raw_selected_candidate_incremental_by_arm": dict(
                    zip(ARMS, selected_array.mean(axis=(0,2,3,4)).tolist(), strict=True)),
            }
    write_json(output, {
        "protocol": PROTOCOL+"-state-effect-v1", "manifest_sha256": manifest_hash, "raw_sha256": pins,
        "source_sha256": file_hash(Path(__file__)),
        "direction": "historical minus fresh gain, positive benefits historical AdamW",
        "matching": "identical checkpoint weights, raw-dot selection and candidate gradients across states",
        "reporting": "one-step descriptive paired comparisons with crossed seed, window and test episode resampling",
        "results": results,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    summarize(a.work, a.output)
