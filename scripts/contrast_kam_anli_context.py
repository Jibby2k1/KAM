#!/usr/bin/env python3
"""Fit disjoint development ANLI context contrasts and evaluate frozen R3."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from audit_kam_natural_data import digest
from calibrate_kam_anli_probabilities import (
    INVERSE_LIMITS,
    PROTOCOL as CALIBRATION,
    RUNS,
    VIEWS,
    collect,
    gold_logloss,
    metrics,
)
from eval_kam_anli import LABELS
from eval_kam_longbench_multifield import document_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-anli-context-contrast-v1"
COEFFICIENTS = (0., .25, .5, .75, 1., 1.25)


def aligned_round3(scores):
    (full, gold), (withheld, withheld_gold) = (scores[3, mode] for mode in VIEWS)
    assert np.array_equal(gold, withheld_gold)
    return full, withheld, gold


def choose(development, output):
    manifest, dev_hashes, values = collect(development)
    assert manifest["calibration_protocol"] == CALIBRATION
    fits = []
    for row in values:
        full, withheld, gold = aligned_round3(row)
        candidates = []
        for coefficient in COEFFICIENTS:
            logits = full - coefficient * withheld
            fit = minimize_scalar(lambda scale: float(gold_logloss(logits, gold, scale).mean()),
                                  bounds=INVERSE_LIMITS, method="bounded", options={"xatol": 1e-9})
            if not fit.success or not INVERSE_LIMITS[0] <= fit.x <= INVERSE_LIMITS[1]:
                raise ValueError(f"Cannot fit a positive inverse temperature for {coefficient}")
            candidates.append({"coefficient": coefficient, "scale": float(fit.x), "dev_nll": float(fit.fun)})
        winner = min(candidates, key=lambda fit: (fit["dev_nll"], fit["coefficient"]))
        cells = dict(zip(COEFFICIENTS, candidates, strict=True))
        fits.append({"grid": candidates, "winner": winner, "temperature": cells[0.], "unit": cells[1.]})
    write_json(output, {"protocol": PROTOCOL, "target_manifest_sha256": manifest["target_manifest_sha256"],
                        "source_sha256": digest(Path(__file__)), "development_sha256": dev_hashes, "fits": fits})


def predictions(logits):
    top = logits == logits.max(axis=1, keepdims=True)
    return np.where(top.sum(axis=1) == 1, logits.argmax(axis=1), -1)


def evaluate(logits, gold, scale):
    values = metrics(logits, gold, scale)
    decision = predictions(logits)
    f1 = {}
    for index, name in enumerate(LABELS):
        truth = gold == index
        predicted = decision == index
        denominator = truth.sum() + predicted.sum()
        f1[name] = float(2 * (truth & predicted).sum() / denominator)
    return {**values, "decision": decision, "correct": decision == gold, "f1": f1,
            "macro_f1": float(np.mean(list(f1.values())))}


def paired(rows, strategy, groups):
    control = [r["temperature"] for r in rows]
    trial = [r[strategy] for r in rows]
    return {
        "changed": [int(np.count_nonzero(a["decision"] != b["decision"])) for a, b in zip(trial, control, strict=True)],
        "gains": [int(np.count_nonzero(a["correct"] & ~b["correct"])) for a, b in zip(trial, control, strict=True)],
        "losses": [int(np.count_nonzero(~a["correct"] & b["correct"])) for a, b in zip(trial, control, strict=True)],
        "accuracy": document_ci(np.stack([a["correct"].astype(float) - b["correct"]
                                           for a, b in zip(trial, control, strict=True)]), groups),
        "nll": document_ci(np.stack([a["records_nll"] - b["records_nll"]
                                      for a, b in zip(trial, control, strict=True)]), groups),
    }


def summarize(lock, test, output):
    fit = read(lock)
    assert fit["protocol"] == PROTOCOL and fit["source_sha256"] == digest(Path(__file__))
    manifest, test_hashes, values = collect(test)
    assert fit["target_manifest_sha256"] == test_hashes["anli-manifest"]
    groups = np.array([r["premise_hash"] for r in manifest["cases"] if r["round"] == 3])
    arms = defaultdict(list)
    for (_, _, arm), raw, selected in zip(RUNS, values, fit["fits"], strict=True):
        full, withheld, gold = aligned_round3(raw)
        arms[arm].append({strategy: evaluate(full - selected[strategy]["coefficient"] * withheld, gold,
                                               selected[strategy]["scale"])
                          for strategy in ("temperature", "winner", "unit")})
    report = {}
    for arm, rows in arms.items():
        cells = {}
        for strategy in rows[0]:
            records = [r[strategy] for r in rows]
            cells[strategy] = {key: float(np.mean([r[key] for r in records]))
                               for key in ("accuracy", "nll", "brier", "ece_10_equal_width", "macro_f1")}
            cells[strategy]["f1"] = {name: float(np.mean([r["f1"][name] for r in records])) for name in LABELS}
            cells[strategy]["compared_with_temperature"] = paired(rows, strategy, groups)
        selected = cells["winner"]["compared_with_temperature"]
        cells["probability_gate"] = (selected["nll"]["mean"] <= -.01 and selected["nll"]["ci95_document"][1] < 0.
                                     and selected["accuracy"]["ci95_document"][0] >= -.01)
        cells["classification_gate"] = (selected["accuracy"]["mean"] >= .02
                                        and selected["accuracy"]["ci95_document"][0] > 0.)
        report[arm] = cells
    write_json(output, {"protocol": PROTOCOL, "cohort": len(groups), "source_sha256": digest(Path(__file__)),
                        "raw_sha256": {lock.stem: digest(lock)}, "frozen_test_sha256": test_hashes,
                        "parent_dev_sha256": fit["development_sha256"], "report": report})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="stage", required=True)
    for mode, paths in (("choose", ("development", "output")), ("summary", ("lock", "test", "output"))):
        command = modes.add_parser(mode)
        for name in paths:
            command.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.stage == "choose":
        choose(args.development, args.output)
    else:
        summarize(args.lock, args.test, args.output)
