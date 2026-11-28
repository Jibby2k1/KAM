#!/usr/bin/env python3
"""Apply the dense capability gate and summarize held-out answer-order effects."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from prepare_kam_quality_backbone_transfer import MODEL_REVISION, PROTOCOL, WEIGHT_SHA256, dump, file_sha


def checked(manifest_path, outcome_path, phase):
    manifest, outcome = (json.loads(path.read_text()) for path in (manifest_path, outcome_path))
    assert manifest["protocol"] == outcome["protocol"] == PROTOCOL
    assert (outcome["revision"], outcome["weights_sha256"]) == (MODEL_REVISION, WEIGHT_SHA256)
    assert outcome["phase"] == phase and outcome["complete"]
    assert file_sha(manifest_path) == outcome["manifest_sha256"]
    selected = manifest["selected"]
    records = outcome["records"]
    assert [r["id"] for r in selected] == [r["id"] for r in records]
    assert len(selected) == (16 if phase == "dev" else 48)
    return selected, records


def outcomes(selected, records, policy):
    aligned = np.empty((len(selected), 4, 4))
    times = []
    for i, (item, row) in enumerate(zip(selected, records, strict=True)):
        values = row["policies"][policy]
        logits = np.array(values["logits"])
        assert logits.shape == (4, 4) and np.isfinite(logits).all()
        for j, order in enumerate(item["orders"]):
            aligned[i, j, order] = logits[j]
        if policy != "short":
            assert values["widths"] == item["lengths"]
        assert len(values["elapsed_ms"]) == 4 and min(values["elapsed_ms"]) > 0
        times.append(values["elapsed_ms"])
    gold = np.array([item["answer"] for item in selected])
    match = gold[:, None] == np.arange(4)
    def is_correct(scores, expected):
        return np.where(expected, scores, -np.inf).max(-1) > np.where(expected, -np.inf, scores).max(-1)

    balanced = aligned.mean(axis=1)
    centered = balanced - balanced.max(axis=-1, keepdims=True)
    nll = np.log(np.exp(centered).sum(axis=-1)) - centered[np.arange(len(gold)), gold]
    return {"original": is_correct(aligned[:, 0], match), "balanced": is_correct(balanced, match),
            "all_four": is_correct(aligned, match[:, None, :]).all(axis=-1), "nll": nll, "times": np.array(times)}


def paired(left, right, article_ids):
    groups, indices = np.unique(article_ids, return_inverse=True)
    sizes = np.bincount(indices)
    delta = left.astype(float) - right.astype(float)
    totals = np.bincount(indices, weights=delta)
    choices = np.random.default_rng(873051).integers(len(groups), size=(20_000, len(groups)))
    simulated = totals[choices].sum(axis=1) / sizes[choices].sum(axis=1)
    return {"mean": float(delta.mean()), "paired_article_bootstrap95": np.quantile(simulated, (.025, .975)).tolist()}


def table(selected, methods):
    strata = {"full": np.ones(len(selected), dtype=bool),
              "publisher_hard": np.array([bool(row["hard"]) for row in selected]),
              "2k_to_4k": np.array([row["bucket"] == "2048-4096" for row in selected]),
              "over_4k": np.array([row["bucket"] == "4097-8192" for row in selected])}
    articles = np.array([row["article_id"] for row in selected])
    result = {}
    for label, include in strata.items():
        data = {}
        for name, scores in methods.items():
            data[name] = {k: float(v[include].mean()) for k, v in scores.items() if k != "times"}
            data[name]["p50_scoring_wall_ms"] = float(np.median(scores["times"][include]))
        diffs = {}
        for method in methods:
            others = [name for name in ("dense", "protected") if name in methods and name != method]
            diffs[method] = {other: {k: paired(methods[method][k][include], methods[other][k][include], articles[include])
                                     for k in ("balanced", "nll")} for other in others}
        result[label] = {"n": int(include.sum()), "articles": len(set(articles[include])),
                         "methods": data, "contrasts": diffs}
    return result


def summarize(args):
    selected, records = checked(args.manifest, args.outcomes, args.phase)
    policies = ("dense", "short") if args.phase == "dev" else ("dense", "protected", "tail256", "tail1024")
    assert all(set(r["policies"]) == set(policies) for r in records)
    values = {policy: outcomes(selected, records, policy) for policy in policies}
    summary = table(selected, values)
    record = {"protocol": PROTOCOL, f"{args.phase}_manifest_sha256": file_sha(args.manifest),
              f"{args.phase}_outcome_sha256": file_sha(args.outcomes), "table": summary}
    if args.phase == "dev":
        dense, short = values["dense"]["balanced"], values["short"]["balanced"]
        advantage = float(dense.mean() - short.mean())
        record["gate"] = {"passed": bool(dense.mean() >= .35 and advantage >= .08),
                          "dense_accuracy": float(dense.mean()), "short_accuracy": float(short.mean()),
                          "full_minus_short": advantage, "minimum_accuracy": .35, "minimum_advantage": .08}
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "test"))
    for name in ("manifest", "outcomes", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    dump(args.output, summarize(args))
