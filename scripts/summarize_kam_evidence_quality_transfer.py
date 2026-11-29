#!/usr/bin/env python3
"""Replay evidence-loss transfer with native accuracy, answer-slot bias and context gain."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_quality_native import PROTOCOL as NATIVE_PROTOCOL
from summarize_kam_distant_ablation import continuous_interval
from summarize_kam_evidence_loss import ARMS, OBJECTIVES
from summarize_kam_pretrained_endpoint_selection import family_difference
from summarize_kam_quality_native import MEASURES, per_example

PROTOCOL = "kam-evidence-quality-transfer-v1"
POLICIES = (*ARMS, "question-only")
CONTINUOUS = ("margin", "choice_nll", "ab_slot_mass")


def audit(work, manifest, names):
    hashes, results = {}, {}
    for seed, arm, objective in product(SEEDS, ARMS, OBJECTIVES):
        name = f"{seed}-{arm}-{objective}"
        fit = work / f"eval-{name}.json"
        path = work / f"quality-transfer-{name}.json"
        base, res = map(read, (fit, path))
        assert (res["protocol"], res["seed"], res["training_arm"], res["objective"]) == (PROTOCOL, seed, arm, objective)
        assert res["quality_manifest_sha256"] == digest(manifest)
        assert res["core_eval_sha256"] == digest(fit) and res["adapter_sha256"] == base["updated_adapter_sha256"]
        assert res["gpu"] == base["gpu"] and set(res["outcomes"]) == set(POLICIES)
        for mode, records in res["outcomes"].items():
            assert [r["id"] for r in records] == names
            values = np.array([r["logits"] for r in records])
            assert values.shape == (len(names),4,4) and np.isfinite(values).all()
            results[seed, arm, objective, mode] = values
        hashes[path.stem] = digest(path)
    return results, hashes


def summarize(work, manifest_path):
    manifest = read(manifest_path)
    assert manifest["protocol"] == NATIVE_PROTOCOL
    rows = manifest["selected"]
    names = [r["id"] for r in rows]
    articles = np.array([r["article_id"] for r in rows])
    assert len(set(articles)) == 113 and len(names) == len(set(names)) == 452
    assert all(len(set(r["lengths"])) == 1 for r in rows)
    lengths = np.array([r["lengths"][0] for r in rows])
    answers = np.array([r["answer"] for r in rows])
    orders = np.array([r["orders"] for r in rows])
    assert np.all(np.sort(orders,axis=-1) == np.arange(4)) and np.all(orders[:,0] == np.arange(4))
    hard = np.array([r["hard"] for r in rows], dtype=bool)
    results, hashes = audit(work, manifest_path, names)
    all_values = {}
    for train, obj, mode in product(ARMS, OBJECTIVES, POLICIES):
        raw = np.stack([results[s, train, obj, mode] for s in SEEDS])
        centered = np.exp(raw - raw.max(axis=-1, keepdims=True))
        mass = (centered[..., :2].sum(axis=-1) / centered.sum(axis=-1)).mean(axis=-1)
        assert np.isfinite(mass).all()
        all_values[train, obj, mode] = per_example(raw, orders, answers) | {"ab_slot_mass": mass}
    outcomes = {}
    groups = (("all", np.ones_like(hard)), ("hard", hard), ("other", ~hard),
              ("through-4k", lengths <= 4096), ("over-4k", lengths > 4096))
    for cohort, keep in groups:
        values = {k: {m: array[:, keep] for m, array in cell.items()} for k, cell in all_values.items()}
        ids = articles[keep]
        comparisons, context = {}, {}
        for arm, mode in product(ARMS, POLICIES):
            ctrl, enabled = (values[arm, obj, mode] for obj in OBJECTIVES)
            paired = {m: family_difference(enabled[m], ctrl[m], ids) for m in MEASURES}
            paired.update({m: continuous_interval(enabled[m]-ctrl[m], ids) for m in CONTINUOUS})
            comparisons[f"{arm}_{mode}"] = paired
            if mode in ARMS:
                for obj in OBJECTIVES:
                    v = values[arm, obj, mode]["rotation_mean"]
                    q = values[arm, obj, "question-only"]["rotation_mean"]
                    context[f"{arm}-{obj}_{mode}"] = family_difference(v, q, ids)
        outcomes[cohort] = {"questions": int(keep.sum()), "articles": len(set(ids)),
            "cells": {f"{a}-{o}_{m}": {k: float(v.mean()) for k,v in cell.items()}
                      for (a,o,m),cell in values.items()},
            "evidence_effect": comparisons, "with_article_minus_question_only": context}
    return {"protocol": PROTOCOL, "quality_manifest_sha256": digest(manifest_path), "raw_sha256": hashes, "outcomes": outcomes}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "quality_manifest", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    write_json(a.output, summarize(a.work, a.quality_manifest))
