#!/usr/bin/env python3
"""Regroup original frozen MMLU decisions using the authors' subject taxonomy."""

import argparse
import ast
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from kam_math_kl_protocol import write_json

SEEDS = (731201, 731211, 731221)
ARMS = ("pretrained", "kam", "dot")
RECIPE = "lower_lr_kl05"
TAXONOMY = "e977fffa5356ab73c7da5e55003af48c2dcc6bf32155c787d0c0f42e76844f76"
DRAWS = 10000
COUNT = 14042


def subjects(path):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == TAXONOMY
    definitions = {line.targets[0].id: ast.literal_eval(line.value) for line in ast.parse(raw).body
                   if isinstance(line, ast.Assign)}
    top = {sub: category for category, names in definitions["categories"].items() for sub in names}
    return {subject: top[names[0]] for subject, names in definitions["subcategories"].items() if len(names) == 1}


def summarize(fitted, reference, taxonomy, rng):
    fitted_results, reference_results = (json.loads(gzip.decompress(x.read_bytes())) for x in (fitted, reference))
    sources, data_pins = {}, {}
    selected = {arm: [] for arm in ARMS}
    reference_identity = None
    for arm in ARMS:
        runs = (0,) if arm == "pretrained" else SEEDS
        for seed in runs:
            recipe = RECIPE if seed else "untouched"
            name = f"mmlu-{seed}-{recipe}-{arm}"
            raw = (fitted_results if seed else reference_results)[name]
            data = json.loads(raw) if isinstance(raw, str) else raw
            canonical = json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            sources[name] = hashlib.sha256(canonical.encode()).hexdigest()
            meta = data["metadata"]
            assert (meta["arm"], meta["seed"], meta["recipe"], meta["task"]) == (arm, seed, recipe, "mmlu")
            marks = [(r["index"], r["subject"], r["prompt_tokens"]) for r in data["records"]]
            assert len(marks) == COUNT and [r[0] for r in marks] == list(range(COUNT))
            identity = ([meta[q] for q in ("model", "revision", "source_sha256", "context_tokens")], marks)
            if reference_identity is None:
                reference_identity = identity
            assert identity == reference_identity
            data_pins[arm] = identity[0]
            selected[arm].append([r["correct"] for r in data["records"]])

    correct = {arm: np.asarray(items, dtype=np.float64) for arm, items in selected.items()}
    comparison = correct["kam"] - correct["dot"]
    names = np.asarray([r[1] for r in reference_identity[1]])
    assert set(names) == taxonomy.keys() and len(taxonomy) == 57
    categories = sorted(set(taxonomy.values()))
    by_subject, bootstrap = {}, {}
    for name in taxonomy:
        keep = names == name
        values, counts = np.unique(comparison[:, keep].mean(axis=0), return_counts=True)
        bootstrap[name] = (rng.multinomial(int(keep.sum()), counts / counts.sum(), size=DRAWS) @ values) / keep.sum()
        by_subject[name] = {"n": int(keep.sum()), "domain": taxonomy[name],
                            "accuracy": {arm: float(x[:, keep].mean()) for arm, x in correct.items()},
                            "paired_seeds": comparison[:, keep].mean(axis=1).tolist()}

    def stats(subset, macro=False):
        cells = [by_subject[name] for name in subset]
        counts = np.array([v["n"] for v in cells])
        weights = np.ones_like(counts) if macro else counts
        observations = np.vstack([bootstrap[name] for name in subset])
        paired = float(np.average([np.mean(v["paired_seeds"]) for v in cells], weights=weights))
        fixed = np.average(observations,axis=0,weights=weights)
        draw = rng.integers(len(cells),size=observations.T.shape)
        varied = (np.take_along_axis(observations.T, draw, axis=1) * weights[draw]).sum(axis=1) / weights[draw].sum(axis=1)
        return {"questions": int(counts.sum()), "subjects": len(cells),
                "accuracy": {arm: float(np.average([v["accuracy"][arm] for v in cells],weights=weights)) for arm in ARMS},
                "difference": paired, "paired_seed_differences": np.average(
                    [v["paired_seeds"] for v in cells], axis=0, weights=weights).tolist(),
                "fixed_subjects_ci95": np.quantile(fixed,(.025,.975)).tolist(),
                "subject_mix_ci95": np.quantile(varied,(.025,.975)).tolist()}

    groups = {cat: stats([k for k in taxonomy if taxonomy[k] == cat]) for cat in categories}
    return {"published_archive_sha256": {fitted.name:hashlib.sha256(fitted.read_bytes()).hexdigest(),
                                         reference.name:hashlib.sha256(reference.read_bytes()).hexdigest()},
            "canonical_receipt_sha256": sources, "dataset_model_identity": data_pins,
            "item_micro": stats(list(taxonomy)), "subject_macro": stats(list(taxonomy),macro=True),
            "by_domain": groups, "by_subject": by_subject,
            "subject_direction_counts": {str(sign):sum(bool(np.sign(np.mean(v["paired_seeds"])) == sign)
                                                         for v in by_subject.values()) for sign in (-1,0,1)}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fitted", "reference", "taxonomy", "output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    write_json(a.output, {"protocol":"kam-mmlu-domain-regrouping-v1","taxonomy_sha256":TAXONOMY,
                          **summarize(a.fitted, a.reference, subjects(a.taxonomy), np.random.default_rng(835729))})
