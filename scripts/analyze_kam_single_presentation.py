#!/usr/bin/env python3
"""Replay label-free slot calibration on disjoint mirrored evidence panels."""
import argparse
import gzip
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from summarize_kam_distant_ablation import continuous_interval
from summarize_kam_evidence_loss import ARMS, OBJECTIVES, WIDTHS

PROTOCOL = "kam-single-presentation-calibration-v1"
FALLBACK_QUANTILES = (.10, .25, .50)


def pair_matrix(records, questions):
    expected = [(r["id"], r["family"], order) for r in questions for order in (0, 1)]
    assert [(r["id"], r["family"], r["expected"]) for r in records] == expected
    values = np.array([r["margin"] for r in records]).reshape(len(questions), 2)
    assert np.isfinite(values).all()
    return values


def second_pass(calibrated, mirror, selected, family):
    actual = selected.mean(axis=(1, 2))
    mirror = mirror[..., None]
    gated = np.where(selected, mirror, calibrated).mean(axis=-1)
    random = ((1. - actual[:, None, None]) * calibrated + actual[:, None, None] * mirror).mean(axis=-1)
    return {"fallback_rate": float(selected.mean()), "fallback_by_seed": actual.tolist(),
        "mean_prefill_count": 1. + float(selected.mean()), "accuracy": float(gated.mean()),
        "random_accuracy": float(random.mean()),
        "gain_vs_equal_cost_random": continuous_interval(gated - random, family),
        "gap_vs_full_mirroring": continuous_interval(gated - mirror[..., 0], family)}


def score(values, offset, questions, thresholds):
    centered = values - offset
    original = np.stack((values[..., 0] < 0, values[..., 1] > 0), axis=-1)
    fitted = np.stack((centered[..., 0] < 0, centered[..., 1] > 0), axis=-1)
    half_gap = (values[..., 1] - values[..., 0]) / 2
    center_error = np.abs(values.mean(axis=-1) - offset[..., 0])
    assert np.array_equal(center_error < half_gap, fitted.all(axis=-1))
    mirror = half_gap > 0
    row = {}
    linked = np.array([r["anchored_foil"] for r in questions])
    families = np.array([r["family"] for r in questions])
    for cohort, keep in (("all", np.ones_like(linked)), ("linked", linked), ("unlinked", ~linked)):
        if not keep.any():
            continue
        raw, calibrated = original[:, keep], fitted[:, keep]
        mirrored = mirror[:, keep]
        delta = continuous_interval(calibrated.mean(axis=-1) - raw.mean(axis=-1), families[keep])
        residual = continuous_interval(calibrated.mean(axis=-1) - mirrored, families[keep])
        row[cohort] = {"questions": int(keep.sum()), "mirrored": float(mirrored.mean()),
            "raw_one_presentation": float(raw.mean()), "calibrated_one_presentation": float(calibrated.mean()),
            "raw_both_orders": float(raw.all(axis=-1).mean()), "calibrated_both_orders": float(calibrated.all(axis=-1).mean()),
            "raw_accuracy_by_slot": raw.mean(axis=(0,1)).tolist(), "calibrated_accuracy_by_slot": calibrated.mean(axis=(0,1)).tolist(),
            "median_center_abs_error": float(np.median(center_error[:, keep])), "median_mirrored_half_gap": float(np.median(half_gap[:, keep])),
            "effect_of_offset": delta, "one_presentation_minus_mirrored": residual,
            "second_pass": {str(q): second_pass(calibrated, mirrored, np.abs(centered[:, keep]) <= cut, families[keep])
                            for q, cut in thresholds.items()}}
    return row


def summarize(archive, source, hotpot, musique, replication):
    core = read(source)
    with gzip.open(archive, "rt") as f:
        raw = json.load(f)
    inputs = [hotpot, musique, replication]
    calibration, transfer, heldout = map(read, inputs)
    norms = {}
    outcomes = {}
    for width in WIDTHS:
        dev = calibration["fixture"][width]["questions"]
        tests = {"musique": transfer["fixture"][width]["questions"]}
        if width == "8192":
            tests["fresh_hotpot"] = heldout["questions"]
        assert len(dev) == len({r["id"] for r in dev}) == 128
        assert all({r["id"] for r in dev}.isdisjoint(r["id"] for r in panel) for panel in tests.values())
        norms[width], outcomes[width] = {}, {name: {} for name in tests}
        for arm, objective, inference in product(ARMS, OBJECTIVES, ARMS):
            cell = f"{arm}-{objective}_{inference}"
            runs = []
            for seed in SEEDS:
                key = f"eval-{seed}-{arm}-{objective}"
                original = raw[key].encode("utf-8")
                assert core["raw_sha256"][key] == hashlib.sha256(original).hexdigest()
                record = json.loads(original)
                assert record["eval_manifest_sha256"] == list(map(digest, (musique, hotpot, replication)))
                runs.append(record["outcomes"][width][inference])
            development = np.stack([pair_matrix(r["hotpot"], dev) for r in runs])
            centers = development.mean(axis=-1)
            # Pair centers use neither the gold order nor the labels.
            offset = np.median(centers, axis=-1)[:, None, None]
            thresholds = {q: np.quantile(np.abs(development - offset), q, axis=(1, 2),
                                         method="inverted_cdf")[:, None, None] for q in FALLBACK_QUANTILES}
            norms[width][cell] = {"calibration_questions": len(dev), "offsets_by_seed": offset.ravel().tolist(),
                                "margin_thresholds_by_seed": {str(q): v.ravel().tolist() for q, v in thresholds.items()}}
            for domain, panel in tests.items():
                values = np.stack([pair_matrix(r[domain], panel) for r in runs])
                outcomes[width][domain][cell] = score(values, offset, panel, thresholds)
    return {"protocol": PROTOCOL, "source_summary_sha256": digest(source), "archive_sha256": digest(archive),
            "calibration_fixture_sha256": digest(hotpot), "target_fixture_sha256": list(map(digest, (musique, replication))),
            "offsets": norms, "outcomes": outcomes}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "source", "hotpot", "musique", "replication", "output"):
        cli.add_argument(arg, type=Path)
    a = cli.parse_args()
    write_json(a.output, summarize(a.archive, a.source, a.hotpot, a.musique, a.replication))
