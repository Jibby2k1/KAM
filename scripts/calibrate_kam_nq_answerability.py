#!/usr/bin/env python3
"""Calibrate frozen answerability scores on article-disjoint Natural Questions data."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_squad_answerability_transfer import LABELS, NQ_PROTOCOL, SCORES, article_ci, load_outcomes
from fit_kam_qasper_sufficiency import MAX_CAL_LOSS, SEED_CAL_LOSS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from summarize_kam_qasper_abstention import best, override, sweep


PROTOCOL = NQ_PROTOCOL + "-disjoint-calibration"


def verify_split(calibration, test):
    for field in ("id", "title_sha256", "question_sha256", "input_sha256"):
        groups = [{pair[label][field] for pair in panel["pairs"] for label in LABELS}
                  for panel in (calibration, test)]
        assert len(groups[0]) == 144 and len(groups[1]) == 192 and groups[0].isdisjoint(groups[1]), field


def arrays(rows):
    return {key: np.array([[r[key] for r in group] for group in rows])
            for key in ("f1", "em", "abstained", *SCORES)}


def lock(work, test_manifest):
    cal_manifest, data, _, hashes = load_outcomes(work, "nq")
    verify_split(cal_manifest, read(test_manifest))
    assert cal_manifest["reserved_test_manifest_sha256"] == digest(test_manifest)
    values = arrays(data)
    native = np.arange(values["f1"].shape[1]) % 2 == 1
    base = {"answer_f1": values["f1"], "abstained": values["abstained"]}
    choices = {name: best(sweep(base, values[name], native), MAX_CAL_LOSS, SEED_CAL_LOSS) for name in SCORES}
    return {"protocol": PROTOCOL, "calibration_manifest_sha256": digest(work/"nq-transfer-manifest.json"),
            "test_manifest_sha256": digest(test_manifest), "cutoffs": choices, "calibration_pairs": int(native.sum()),
            "calibration_native_abstention": float(values["abstained"][:, native].mean()),
            "calibration_supported_f1": float(values["f1"][:, ~native].mean()),
            "raw_sha256": hashes, "budgets": {"mean_f1": MAX_CAL_LOSS, "worst_seed_f1": SEED_CAL_LOSS}}


def summarize(work, lock_path):
    frozen = read(lock_path)
    assert frozen["protocol"] == PROTOCOL
    assert frozen["test_manifest_sha256"] == digest(work/"nq-transfer-manifest.json")
    manifest, data, _, hashes = load_outcomes(work, "nq")
    values = arrays(data)
    titles = np.array([r["unanswerable"]["title_sha256"] for r in manifest["pairs"]])
    outcomes, rates = {}, {}
    for name, cutoff in [("ordinary", None), *((name, frozen["cutoffs"][name]["threshold"]) for name in SCORES)]:
        forced = override(values.get(name, values["f1"]), cutoff)
        abstain = values["abstained"] | forced
        f1 = np.where(forced, 0, values["f1"])
        outcomes[name] = (abstain[:, 1::2].astype(float), f1[:, ::2])
        rates[name] = {"native_abstention": float(abstain[:, 1::2].mean()),
                       "supported_false_abstention": float(abstain[:, ::2].mean()),
                       "supported_f1": float(f1[:, ::2].mean()),
                       "supported_em": float(np.where(forced, 0, values["em"])[:, ::2].mean())}

    def effect(name, control):
        n, f1 = (a - b for a, b in zip(outcomes[name], outcomes[control], strict=True))
        return {"native_abstention": article_ci(n, titles), "native_abstention_by_seed": n.mean(axis=1).tolist(),
                "supported_f1": article_ci(f1, titles)}

    primary = effect("paired_only", "original_margin")
    ordinary = effect("paired_only", "ordinary")
    return {"protocol": PROTOCOL, "choice_sha256": digest(lock_path), "raw_sha256": hashes,
            "test_pairs": len(titles), "quality": rates, "delta_vs_ordinary": {name: effect(name, "ordinary") for name in SCORES},
            "paired_only_vs_calibrated_margin": primary, "paired_only_gates": {
                "native_improves_calibrated_margin": primary["native_abstention"]["article_bootstrap95_given_seeds"][0] > 0,
                "native_gain_at_least_five_points_vs_ordinary": ordinary["native_abstention"]["pair_mean"] >= .05,
                "native_recovery_confirmed_vs_ordinary": ordinary["native_abstention"]["article_bootstrap95_given_seeds"][0] > 0,
                "native_two_positive_seeds_vs_ordinary": sum(x > 0 for x in ordinary["native_abstention_by_seed"]) >= 2,
                "supported_f1_noninferior_vs_ordinary": ordinary["supported_f1"]["article_bootstrap95_given_seeds"][0] >= -.02}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "summary"))
    for name in ("work", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    action = lock if args.action == "lock" else summarize
    write_json(args.output, action(args.work, args.reference))
