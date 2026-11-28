#!/usr/bin/env python3
"""Allocate the original MuSiQue dense budget by Llama key–value head groups."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_evidence_fallback import HEADS, LAYERS, N_FLASH, QUERIES, REGIONS
from kam_dense_head_schedule import select_dense_heads
from kam_math_kl_protocol import write_json

PROTOCOL = "kam-distant-evidence-head-layout-v1"
GROUP_WIDTH = 4


def load_mass(archive, panel, selection, policy_checksum):
    values = []
    for seed in SEEDS:
        name = f"{panel}-mass-{seed}"
        raw = archive[name]
        record = json.loads(raw)
        assert record["seed"] == seed and record["spans_sha256"] == selection["spans_sha256"]
        assert tuple(record["queries"]) == QUERIES and tuple(record["regions"]) == REGIONS
        count = len(record["presentations"])
        if panel == "dev":
            assert count == selection["dev_presentations"] and record["selection_sha256"] is None
            assert hashlib.sha256(raw.encode()).hexdigest() == selection["dev_mass_sha256"][name]
        else:
            assert count == 640 and record["selection_sha256"] == policy_checksum
        value = np.asarray(record["sum_mass"]) / count
        assert value.shape == (LAYERS, HEADS, len(QUERIES), len(REGIONS), 2)
        assert np.isfinite(value).all()
        values.append(value)
    return np.stack(values)


def metrics(mass, mask):
    full, protected = mass[..., 0], mass[..., 1]
    covered = np.where(mask[None, :, :, None, None], full, protected)
    pooled = covered.sum(axis=(0, 1, 2)) / full.sum(axis=(0, 1, 2))
    per_seed = covered.sum(axis=(1, 2)) / full.sum(axis=(1, 2))
    return {q: {span: {"retained_fraction": float(pooled[qi, si]),
                       "retained_fraction_by_seed": per_seed[:, qi, si].tolist()}
                for si, span in enumerate(REGIONS)} for qi, q in enumerate(QUERIES)}


def compare(archive_path, selection_path, baseline_path):
    selection = json.loads(selection_path.read_text())
    baseline = json.loads(baseline_path.read_text())
    assert baseline["selection_sha256"] == digest(selection_path)
    with gzip.open(archive_path, "rt") as data:
        archive = json.load(data)
    dev = load_mass(archive, "dev", selection, digest(selection_path))
    region = REGIONS.index("earlier_outside_first")
    weights = (dev[..., region, 0] - dev[..., region, 1]).mean(axis=(0, 3))
    np.testing.assert_allclose(weights.mean(axis=1), selection["mean_omitted_mass_by_layer"], atol=1e-14, rtol=0)
    cost = weights[:, :, None] * np.eye(HEADS)

    budget = HEADS * N_FLASH
    whole = select_dense_heads(cost, budget=budget, group_width=HEADS, max_mixed=0)
    assert [layer for layer, bits in enumerate(whole) if bits] == selection["flash_layers_zero_based"]
    masks = {"all_protected": np.zeros((LAYERS, HEADS), dtype=bool),
             "periodic_16": np.broadcast_to(np.arange(LAYERS)[:, None] % 2 == 0, (LAYERS, HEADS)),
             "selected_16": (np.array(whole)[:, None] & (1 << np.arange(HEADS))) != 0}
    for mixed in (4, 8, 16, LAYERS):
        allocated = select_dense_heads(cost, budget=budget, group_width=GROUP_WIDTH, max_mixed=mixed)
        dense = (np.array(allocated)[:, None] & (1 << np.arange(HEADS))) != 0
        assert dense.sum() == budget
        masks[f"groups_up_to_{mixed}"] = dense

    test = load_mass(archive, "holdout", selection, digest(selection_path))
    result = {}
    for name, mask in masks.items():
        result[name] = {"dense_heads_zero_based": [np.flatnonzero(row).tolist() for row in mask],
                        "n_dense_layer_heads": int(mask.sum()),
                        "n_mixed_layers": int((mask.any(axis=1) & ~mask.all(axis=1)).sum()),
                        "dev": metrics(dev, mask), "holdout": metrics(test, mask)}
    expected = baseline["mass"]["holdout"]["pooled"]["choice/earlier_outside_first"]
    for new, old in (("all_protected", "protected-32"), ("periodic_16", "periodic-16"), ("selected_16", "selected-16")):
        actual = result[new]["holdout"]["choice"]["earlier_outside_first"]["retained_fraction"]
        assert np.isclose(actual, expected[old]["retained_fraction"], atol=1e-13, rtol=0)
    return {"protocol": PROTOCOL, "archive_sha256": digest(archive_path), "selection_sha256": digest(selection_path),
            "baseline_summary_sha256": digest(baseline_path), "dense_head_budget": budget, "group_width": GROUP_WIDTH,
            "development_presentations_per_seed": selection["dev_presentations"], "holdout_presentations_per_seed": 640,
            "policies": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "selection", "baseline", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_json(args.output, compare(args.archive, args.selection, args.baseline))
