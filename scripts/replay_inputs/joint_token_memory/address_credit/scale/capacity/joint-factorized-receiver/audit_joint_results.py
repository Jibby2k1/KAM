"""Independently check source lineage, scores, and the held advancement decision."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = (220517, 220531, 220549)
COHORTS = {"web": (512, 65536), "policy": (12, 12288)}
ARMS = ("factorized", "mixture", "origin", "wide_reference")
TERMS = ("nll", "membership", "conditional")
THRESHOLD = .003
DRAWS = 10000


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    report = read(root / "JOINT_FACTOR_RESULTS.json")
    seal_path = root / "JOINT_TRAIN_SEAL.json"
    seal = read(seal_path)
    tape_path = root / "joint_holdout" / "tape" / "receipt.json"
    tape = read(tape_path)
    bank = read(root / "joint_holdout" / "bank" / "receipt.json")
    assert bank["tape"] == digest(tape_path)
    assert report["train_seal"] == digest(seal_path)
    assert report["protocol"] == seal["protocol"] == digest(root / "JOINT_FACTOR_PROTOCOL.md")
    assert report["aggregate"] == digest(root / "summarize_joint_factor.py")
    assert report["minimum_gain"] == THRESHOLD and report["bootstrap"] == DRAWS
    decisions = {}
    for cohort, (group_count, target_count) in COHORTS.items():
        for width in (192, 288):
            scores = []
            for seed in SEEDS:
                file = root / "joint_holdout" / "scores" / f"{cohort}-{width}-{seed}.json"
                score = read(file)
                assert (score["role"], score["width"], score["seed"]) == (cohort, width, seed)
                assert (score["groups"], score["targets"]) == (group_count, target_count)
                assert score["scoring"] == digest(root / "score_joint_factor.py")
                assert score["seal"] == report["train_seal"]
                assert score["tape"] == tape["roles"][cohort]["sha256"]
                assert score["bank"] == bank["roles"][cohort]["hash"]
                for arm in ARMS[:2]:
                    entry = seal["runs"][f"{width}-{seed}-{arm}"]
                    assert score["checkpoint"][arm] == entry["final"]
                    assert score["checkpoint"]["origin"] == entry["origin"]
                scores.append(score["scores"])
            keys = sorted(scores[0]["factorized"])
            assert len(keys) == group_count
            counts = np.array([scores[0]["factorized"][g]["n"] for g in keys])
            assert sum(counts) == target_count and min(counts) > 0
            published = report["panels"][cohort][str(width)]
            vals = {}
            for arm in ARMS:
                for seed_scores in scores:
                    assert set(seed_scores[arm]) == set(keys)
                    np.testing.assert_array_equal([seed_scores[arm][g]["n"] for g in keys], counts)
                metrics = TERMS if arm != "wide_reference" else ("nll",)
                vals[arm] = {k: np.array([[s[arm][g][k] for s in scores] for g in keys])
                             for k in metrics}
                for k, values in vals[arm].items():
                    assert bool(np.isfinite(values).all())
                    np.testing.assert_allclose(values.sum()/(target_count*len(SEEDS)),
                                               published["arms"][arm][k], atol=1e-12, rtol=0)
                if arm != "wide_reference":
                    np.testing.assert_allclose(vals[arm]["membership"] + vals[arm]["conditional"],
                                               vals[arm]["nll"], atol=1e-8, rtol=0)
            gen = np.random.default_rng(793731)
            groups = gen.multinomial(group_count, np.full(group_count, 1/group_count), size=DRAWS)
            seeds = gen.multinomial(len(SEEDS), np.full(len(SEEDS), 1/len(SEEDS)), size=DRAWS)
            for pair in (("factorized", "mixture"), ("factorized", "origin"), ("mixture", "origin")):
                for k in TERMS:
                    a, b = pair
                    delta = vals[b][k] - vals[a][k]
                    observed = delta.sum(axis=0) / target_count
                    draws = (groups @ delta * seeds).sum(axis=1) / (groups @ counts * len(SEEDS))
                    interval = np.quantile(draws, [.025, .975])
                    row = published["contrasts"][f"{a} vs {b}"][k]
                    np.testing.assert_allclose(observed, row["seed_gains"], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(observed.mean(), row["gain"], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(interval, row["interval"], atol=1e-12, rtol=0)
                    assert row["passes"] == bool(observed.mean() >= THRESHOLD and interval[0] > 0)
                    if pair == ("factorized", "mixture") and k == "nll":
                        decisions[f"{cohort}-{width}"] = row["passes"]
    assert report["passes"] == all(decisions.values())
    return decisions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt_root", type=Path)
    print(json.dumps(verify(p.parse_args().receipt_root), sort_keys=True))
