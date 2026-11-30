#!/usr/bin/env python3
"""Replay fixed first-decision overrides on the recorded QASPER batch layout."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from fit_kam_qasper_sufficiency import COMMON, INDIVIDUAL, PROBE, WINDOW, collect, matrix
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, NATIVE, PROTOCOL, SEEDS, read
from summarize_kam_qasper_abstention import override


def replay(work, manifest, choice_path, blend_path):
    spec, choice, blend = map(read, (manifest, choice_path, blend_path))
    assert blend["raw_sha256"] == choice["raw_sha256"]
    cases, records, _, timings, _, _, hashes = collect(work, manifest, "test", choice_path)
    native = np.array([row["cohort"] == NATIVE for row in cases])
    margin = matrix(cases, records, WINDOW, "margin")
    joint_score = matrix(cases, records, PROBE, "score")
    actual_joint = matrix(cases, records, PROBE, "forced")
    policies = {
        PROBE: override(joint_score, choice["cutoffs"][PROBE]["threshold"]),
        COMMON: override(margin, choice["cutoffs"][COMMON]["threshold"]),
        INDIVIDUAL: np.array([override(scores, cutoff) for scores, cutoff in zip(
            margin, choice["cutoffs"][INDIVIDUAL]["thresholds"], strict=True)]),
        "blend": override(margin + blend["probe_weight"]*joint_score, blend["choice"]["threshold"]),
        "native_only_oracle": np.broadcast_to(native, margin.shape),
    }
    assert np.array_equal(policies[PROBE], actual_joint)

    def request_steps(mode):
        tokens, capped = (matrix(cases, records, mode, key) for key in ("tokens", "cap"))
        assert np.array_equal(capped, tokens == spec["decode_cap"])
        return tokens + ~capped

    for mode in (*spec["readers"], PROBE):
        predicted = request_steps(mode).reshape(len(SEEDS), -1, BATCH).max(axis=-1)
        observed = np.array([[r[mode]["decode_steps"] for r in timings[seed]] for seed in SEEDS])
        assert np.array_equal(predicted, observed)

    original = request_steps(WINDOW)
    original_batches = original.reshape(-1, BATCH)
    original_rounds = original_batches.max(axis=1)
    results = {}
    for name, forced in policies.items():
        replayed = np.where(forced, 1, original)
        rounds = replayed.reshape(-1, BATCH).max(axis=-1)
        saved = original_rounds - rounds
        longest = original_batches == original_rounds[:, None]
        assert np.array_equal(saved > 0, ((~longest | forced.reshape(-1, BATCH)).all(axis=1)) & (original_rounds > 1))
        results[name] = {
            "all_overrides": int(forced.sum()), "native_overrides": int((forced & native).sum()),
            "saved_request_steps": int((original-replayed).sum()), "shortened_batches": int((saved > 0).sum()),
            "saved_batch_rounds": int(saved.sum()), "fraction_batch_rounds_saved": float(saved.sum()/original_rounds.sum()),
        }
    return {"protocol": PROTOCOL + "-first-decision-batch-exit", "raw_sha256": hashes | {
                "qasper-sufficiency-choice": digest(choice_path), "qasper-sufficiency-blend-choice": digest(blend_path)},
            "baseline_request_steps": int(original.sum()), "baseline_batch_rounds": int(original_rounds.sum()),
            "batches": len(original_rounds), "verified_measured_round_counts": len(original_rounds)*(len(spec["readers"])+1),
            "replayed_policies": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "manifest", "choice", "blend", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    write_json(a.output, replay(a.work, a.manifest, a.choice, a.blend))
