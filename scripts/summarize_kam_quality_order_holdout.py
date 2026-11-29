#!/usr/bin/env python3
"""Calibrate additive option slots without labels and evaluate tied order controls."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_quality_order_holdout import ARTICLES, PROTOCOL, TRAIN_ENTRY
from summarize_kam_distant_ablation import continuous_interval
from summarize_kam_evidence_quality_transfer import audit
from summarize_kam_pretrained_endpoint_selection import family_difference
from summarize_kam_quality_native import per_example


OBJECTIVES = ("control", "evidence")
RUNTIMES = ("flash", "protected")


def estimate_offset(raw, article_id):
    centered = raw - raw.mean(axis=-1, keepdims=True)
    question_mean = centered.mean(axis=-2)
    offset = np.stack([question_mean[article_id == article].mean(axis=0)
                       for article in np.unique(article_id)]).mean(axis=0)
    assert abs(offset.sum()) < 1.e-10
    return offset.tolist()


def calibrate(work, manifest):
    spec = read(manifest)
    rows = spec["selected"]
    items = [r["id"] for r in rows]
    article = np.asarray([r["article_id"] for r in rows])
    orders = np.asarray([r["orders"] for r in rows])
    assert len(items) == 452 and len(set(article)) == 113
    assert np.all(np.sort(orders, axis=1) == np.arange(4)[None, :, None])
    raw, hashes = audit(work, manifest, items)
    offsets = {f"{seed}-{objective}-{mode}": estimate_offset(raw[seed, "protected", objective, mode], article)
               for seed, objective, mode in product(SEEDS, OBJECTIVES, RUNTIMES)}
    return {"protocol": PROTOCOL, "calibration_manifest_sha256": digest(manifest),
            "source_raw_sha256": hashes, "bias_by_seed_fit_and_runtime": offsets}


def score_single(logits, answers):
    gold = np.arange(4) == answers[:, None]
    hit = np.where(gold, logits, -np.inf).max(-1) > np.where(gold, -np.inf, logits).max(-1)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_prob = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
    return {"accuracy": hit, "nll": -np.where(gold, log_prob, 0).sum(-1)}


def summarize(work, manifest_path, calibration_path):
    manifest, calibration = map(read, (manifest_path, calibration_path))
    assert manifest["protocol"] == calibration["protocol"] == PROTOCOL and manifest["source_member"] == TRAIN_ENTRY
    assert manifest["parent_manifest_sha256"] == calibration["calibration_manifest_sha256"]
    rows = manifest["selected"]
    ids = [r["id"] for r in rows]
    article, hard = (np.asarray([r[k] for r in rows]) for k in ("article_id", "hard"))
    assert len(ids) == len(set(ids)) == 2*ARTICLES and len(set(article)) == ARTICLES
    assert all(list(hard[article == a]) == [False, True] for a in np.unique(article))
    orders = np.asarray([r["orders"] for r in rows])
    answers = np.asarray([r["answer"] for r in rows])
    assert np.all(orders[:, 0] == np.arange(4)) and np.all(np.sort(orders, axis=1) == np.arange(4)[None, :, None])
    panels, hashes = {}, {}
    for seed, objective in product(SEEDS, OBJECTIVES):
        name = f"{seed}-protected-{objective}"
        score_path = work / f"quality-order-holdout-{name}.json"
        core_path = work / f"eval-{name}.json"
        raw, core = map(read, (score_path, core_path))
        assert (raw["protocol"], raw["seed"], raw["training_arm"], raw["objective"]) == (PROTOCOL, seed, "protected", objective)
        assert (raw["quality_manifest_sha256"], raw["calibration_sha256"], raw["core_eval_sha256"]) == tuple(
            map(digest, (manifest_path, calibration_path, core_path)))
        assert (raw["adapter_sha256"], raw["gpu"]) == (core["updated_adapter_sha256"], core["gpu"])
        assert set(raw["outcomes"]) == set(RUNTIMES)
        for mode, records in raw["outcomes"].items():
            assert [r["id"] for r in records] == ids
            values = np.asarray([r["logits"] for r in records])
            assert values.shape == (len(rows), 4, 4) and np.isfinite(values).all()
            offset = np.asarray(calibration["bias_by_seed_fit_and_runtime"][f"{seed}-{objective}-{mode}"])
            assert offset.shape == (4,) and np.isfinite(offset).all() and abs(offset.sum()) < 1.e-10
            balanced = per_example(values[None], orders, answers)
            panels[seed, objective, mode] = {"raw": score_single(values[:, 0], answers),
                "calibrated": score_single(values[:, 0] - offset, answers),
                "rotation_balanced": {"accuracy": balanced["rotation_mean"][0], "nll": balanced["choice_nll"][0]}}
        hashes[score_path.stem] = digest(score_path)

    groups = {"all": np.ones(len(rows), dtype=bool), "hard": hard, "other": ~hard}
    groups.update({f"gold_slot_{i}": answers == i for i in range(4)})
    results = {}
    for objective, mode in product(OBJECTIVES, RUNTIMES):
        results[f"{objective}_{mode}"] = {}
        for group, keep in groups.items():
            cond = {tag: {metric: np.stack([panels[seed, objective, mode][tag][metric][keep] for seed in SEEDS])
                          for metric in ("accuracy", "nll")} for tag in ("raw", "calibrated", "rotation_balanced")}
            changes = {}
            for ref in ("raw", "rotation_balanced"):
                a, b = cond["calibrated"], cond[ref]
                changes[f"calibrated_minus_{ref}"] = {
                    "accuracy": family_difference(a["accuracy"], b["accuracy"], article[keep]),
                    "nll": continuous_interval(a["nll"] - b["nll"], article[keep])}
            results[f"{objective}_{mode}"][group] = {"questions": int(keep.sum()),
                "scores": {tag: {m: float(x.mean()) for m, x in v.items()} for tag, v in cond.items()}, "changes": changes}
    primary = results["evidence_protected"]["all"]["changes"]
    raw_delta = primary["calibrated_minus_raw"]["accuracy"]
    oracle_delta = primary["calibrated_minus_rotation_balanced"]["accuracy"]
    return {"protocol": PROTOCOL, "fixture_sha256": digest(manifest_path), "calibration_sha256": digest(calibration_path),
            "raw_sha256": hashes, "calibration_primary_pass": (raw_delta["mean_delta"] >= .02 and
                raw_delta["paired_family_bootstrap95_given_seeds"][0] > 0 and
                sum(delta > 0 for delta in raw_delta["delta_by_seed"]) >= 2),
            "rotation_balanced_noninferiority": oracle_delta["paired_family_bootstrap95_given_seeds"][0] > -.03,
            "outcomes": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("calibrate", "summarize"):
        part = sub.add_parser(mode)
        for name in ("work", "manifest", "output"):
            part.add_argument(name, type=Path)
        if mode == "summarize":
            part.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args()
    result = (calibrate(args.work, args.manifest) if args.mode == "calibrate" else
              summarize(args.work, args.manifest, args.calibration))
    write_json(args.output, result)
