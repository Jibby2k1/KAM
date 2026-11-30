#!/usr/bin/env python3
"""Audit length confounding and compute the exact native recovery bootstrap."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from analyze_kam_abstention_frontier import direct, native_bootstrap, prefixes
from fit_kam_qasper_sufficiency import PROBE, WINDOW, collect, matrix
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import NATIVE, SEEDS
from summarize_kam_qasper_open_answer import contrasts


def auc(values, native):
    pairs = values[:, native, None] - values[:, None, ~native]
    strict = (pairs > 0).sum(axis=(1, 2))
    ties = (pairs == 0).sum(axis=(1, 2))
    return ((strict + .5 * ties) / (pairs.shape[1] * pairs.shape[2])).tolist()


def fixed_panel_frontier(values, native, ordinary, f1):
    count = len(SEEDS) * int(native.sum())
    known = len(SEEDS) * int((~native).sum())
    costs = [Fraction(float(x)) for x in np.where(native, 0, f1).ravel()]
    scale = max(x.denominator for x in costs)
    assert all(scale % x.denominator == 0 for x in costs)
    recoverable = (native & ~ordinary).astype(int).ravel()
    rows = [(float(score), int(gain), int(cost * scale))
            for score, gain, cost in zip(values.ravel(), recoverable, costs, strict=True)]
    points = prefixes(rows)
    assert points == direct(rows, [p.cutoff for p in points[1:]])

    def result(point):
        if point is None:
            return None
        return {"additional_native_outcomes": point.gain,
                "additional_native_fraction": float(Fraction(point.gain, count)),
                "supported_f1_cost": float(Fraction(point.cost, scale * known)),
                "threshold": point.cutoff}

    target = next((p for p in points if 20*p.gain >= count), None)
    budget = {str(limit): result(max((p for p in points if 100*p.cost <= limit*scale*known),
                                     key=lambda p: (p.gain, -p.cost))) for limit in (0, 1, 2)}
    return {"cheapest_observed_cutoff_at_five_points": result(target),
            "best_observed_cutoff_by_f1_cost_points": budget}


def report(work, manifest, choice):
    cases, records, edits, _, _, _, hashes = collect(work, manifest, "test", choice)
    native = np.array([r["cohort"] == NATIVE for r in cases])
    clipped = np.array([r["cropped"] for r in cases])
    length = np.array([r["input_tokens"] for r in cases])
    values = {PROBE: matrix(cases, records, PROBE, "score"),
              "original_margin": matrix(cases, records, WINDOW, "margin"),
              "clipped_only": np.tile(clipped.astype(float), (len(SEEDS), 1)),
              "prompt_length_only": np.tile(length.astype(float), (len(SEEDS), 1))}
    ranking = {}
    for tag, mask in (("all", np.ones_like(clipped)), ("cropped", clipped), ("full", ~clipped)):
        labels = native[mask]
        if labels.any() and (~labels).any():
            ranking[tag] = {}
            for key, v in values.items():
                scores = auc(v[:, mask], labels)
                ranking[tag][key] = {"by_seed": scores, "mean": float(np.mean(scores))}

    ordinary = matrix(cases, records, WINDOW, "abstained")
    adjusted = matrix(cases, records, PROBE, "abstained")
    f1 = matrix(cases, records, WINDOW, "answer_f1")
    assert not np.any(ordinary & ~adjusted)
    gains = (adjusted[:, native] & ~ordinary[:, native]).sum(axis=0)
    hist = Counter(map(int, gains))
    n = len(gains)
    ways = native_bootstrap(hist, n)
    total = n**n
    assert ways.get(0, 0) == hist.get(0, 0)**n
    paired = [r for r in cases if "views_sha256" in r]
    paired_labels = np.array([r["support_depth"] for r in paired])

    def direction(suffix):
        delta = np.array([[edits[seed][r["question_id"]]["removed"+suffix] -
                           edits[seed][r["question_id"]]["sham"+suffix] for r in paired] for seed in SEEDS])
        return (delta > 0).astype(float) + .5*(delta == 0)

    def quantile(q):
        cumulative = 0
        for gain, count in sorted(ways.items()):
            cumulative += count
            if cumulative >= q * total:
                return float(Fraction(gain, n * len(SEEDS)))
        raise ValueError("Invalid bootstrap quantile")

    return {"input_hashes": hashes, "native_papers": n, "native_gain_histogram": dict(hist),
            "native_exact_bootstrap95": [quantile(Fraction(1, 40)), quantile(Fraction(39, 40))],
            "native_zero_recovery_resample_probability": float(Fraction(ways.get(0, 0), total)),
            "auc_diagnostic_by_crop": ranking,
            "paired_edit_direction_probe_minus_marker": contrasts(direction("")-direction("_margin"), paired_labels),
            "retrospective_fixed_panel_frontiers": {k: fixed_panel_frontier(v, native, ordinary, f1)
                                                    for k, v in values.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "manifest", "choice", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_json(args.output, report(args.work, args.manifest, args.choice))
