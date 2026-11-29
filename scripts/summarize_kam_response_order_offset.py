#!/usr/bin/env python3
"""Freeze independent choice offsets and score their held-out order robustness."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_native_attention_protocols import WIDE_TAIL_POLICY, WIDE_TAIL_READERS
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_evidence_loss import read
from summarize_kam_answer_abstention_fit import GROUNDED, receipts

DEV_PROTOCOL = "kam-response-window-hotpot-offset-dev-v1"
PROTOCOL = "kam-response-window-hotpot-offset-v1"
TEST_PROTOCOL = "kam-response-window-hotpot-transfer-v1"


def score_table(work, label, protocol, fixture, cases, keys, hashes):
    expected = [(c["id"], c["family"], label) for c in cases for label in (0, 1)]
    margins = {}
    for reader in WIDE_TAIL_READERS:
        scores = []
        for seed in SEEDS:
            path = work / f"response-window-{label}-{seed}-{GROUNDED}-{reader}.json"
            hashes[path.stem] = digest(path)
            raw = read(path)
            weight = keys[seed, GROUNDED]
            assert all(raw[k] == v for k, v in weight.items() if k != "protocol")
            assert raw["fit_protocol"] == weight["protocol"]
            assert (raw["protocol"], raw["reader"], raw["width"], raw["fixture_sha256"]) == (
                protocol, reader, 8192, digest(fixture))
            rows = raw["outcomes"]
            assert [(r["id"], r["family"], r["expected"]) for r in rows] == expected
            scores.append([r["margin"] for r in rows])
        values = np.asarray(scores, dtype=float).reshape(len(SEEDS), len(cases), 2)
        assert np.isfinite(values).all()
        margins[reader] = values
    return margins


def calibrate(work):
    train = work / "answer-abstention-fit" / "manifest.json"
    original = work / "hotpot-manifest.json"
    frozen = work / "replication-manifest.json"
    source = read(work / "evidence-manifest.json")
    assert source["eval_manifest_sha256"][1] == digest(original)
    assert source["eval_manifest_sha256"][-1] == digest(frozen)
    a, b = read(original)["fixture"]["8192"]["questions"], read(frozen)["questions"]
    assert (len(a), len(b)) == (128, 256)
    for key in ("id", "family"):
        assert {r[key] for r in a}.isdisjoint(r[key] for r in b)
    support_a = {i for r in a for i in r["support_ids"]}
    assert support_a.isdisjoint(i for r in b for i in r["support_ids"])
    assert {r["id"] for r in a}.isdisjoint(r["id"] for r in source["questions"])
    assert {r["id"] for r in a}.isdisjoint(r["id"] for r in read(train)["cases"])
    keys, _, hashes = receipts(work, train)
    margins = score_table(work, "offset-dev", DEV_PROTOCOL, original, a, keys, hashes)
    return {"protocol": PROTOCOL, "seed_order": list(SEEDS), "dev_questions": len(a),
            "dev_fixture_sha256": digest(original), "test_fixture_sha256": digest(frozen),
            "offset_by_policy": {r: np.median(array.mean(axis=-1), axis=1).tolist() for r, array in margins.items()},
            "raw_sha256": hashes}


def corrected_metrics(matrix, offset):
    a, b = (matrix[..., s] for s in (0, 1))
    first, second = (a < offset).astype(float), (b > offset).astype(float)
    return {"one_presentation": (first + second) / 2, "both_orders": first * second,
            "mirrored": (b > a).astype(float)}


def summarize(work, path):
    choice = read(path)
    assert choice == calibrate(work)
    keys, _, hashes = receipts(work, work / "answer-abstention-fit" / "manifest.json")
    hashes.update(choice["raw_sha256"])
    fixture = work / "replication-manifest.json"
    cases = read(fixture)["questions"]
    assert digest(fixture) == choice["test_fixture_sha256"]
    margins = score_table(work, "hotpot", TEST_PROTOCOL, fixture, cases, keys, hashes)
    families = np.asarray([r["family"] for r in cases])
    linked = np.asarray([q["anchored_foil"] for q in cases], dtype=bool)
    per_policy = {}
    for mode, data in margins.items():
        locked = np.asarray(choice["offset_by_policy"][mode])[:, None]
        original, calibrated = corrected_metrics(data, 0.), corrected_metrics(data, locked)
        assert np.array_equal(original["mirrored"], calibrated["mirrored"])
        per_policy[mode] = (original, calibrated)
    outcomes = {}
    for panel, keep in (("all", np.ones(len(cases), dtype=bool)), ("linked", linked), ("unlinked", ~linked)):
        report = {}
        for mode, (before, after) in per_policy.items():
            report[mode] = {"raw": {k: float(v[:, keep].mean()) for k,v in before.items()},
                            "calibrated": {k: float(v[:, keep].mean()) for k,v in after.items()},
                            "paired": {k: continuous_interval((v - before[k])[:, keep], families[keep]) for k, v in after.items()}}
        main = per_policy[WIDE_TAIL_POLICY][1]
        report["calibrated_256_minus_protected"] = {k: continuous_interval((v - per_policy["protected"][1][k])[:, keep],
                                                                           families[keep]) for k, v in main.items()}
        outcomes[panel] = {"questions": int(keep.sum()), "results": report}
    main = outcomes["all"]["results"][WIDE_TAIL_POLICY]["paired"]["both_orders"]
    passed = (main["mean_delta"] >= .05 and main["paired_family_bootstrap95_given_seeds"][0] > 0
              and sum(v > 0 for v in main["by_seed"]) >= 2)
    return {"protocol": PROTOCOL, "primary_gate": passed, "choice_sha256": digest(path),
            "cohorts": outcomes, "raw_sha256": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--choice", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work, args.choice) if args.choice else calibrate(args.work))
