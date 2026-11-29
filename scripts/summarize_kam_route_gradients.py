#!/usr/bin/env python3
"""Replay per-example agreement of endpoint and direct-route gradients."""
import argparse
import math
from pathlib import Path

import numpy as np

from audit_kam_natural_data import stable
from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import LOSS_WEIGHT, read
from kam_route_supervision_protocol import GRADIENT_PROTOCOL as PROTOCOL, HEAD_BUDGET_RECIPES, LAYERS, ROUTE_WEIGHT


def geometry(rows):
    for row in rows:
        dot, a, b, cosine = (row[k] for k in ("inner_product", "endpoint_norm", "route_norm", "cosine"))
        assert all(math.isfinite(v) for v in (dot, a, b)) and min(a, b) >= 0
        if a == 0 or b == 0:
            assert dot == 0 and cosine is None
        else:
            assert abs(cosine) < 1.00001 and math.isclose(cosine, dot / (a*b), abs_tol=1e-8)
    dots = np.array([r["inner_product"] for r in rows])
    cosines = [r["cosine"] for r in rows if r["cosine"] is not None]
    descent = {}
    for route_weight in (HEAD_BUDGET_RECIPES["all-low"][0], ROUTE_WEIGHT):
        scale = route_weight / LOSS_WEIGHT
        finite = [r for r in rows if r["endpoint_norm"] > 0]
        ratio = np.array([1 + scale * r["inner_product"] / r["endpoint_norm"]**2 for r in finite])
        norm_ratio = [scale * r["route_norm"] / r["endpoint_norm"] for r in finite]
        descent[f"{route_weight:g}"] = {"observations": len(finite), "nonpositive": int((ratio <= 0).sum()),
                                       "endpoint_progress_ratio_min": float(min(ratio)) if finite else None,
                                       "endpoint_progress_ratio_median": float(np.median(ratio)) if finite else None,
                                       "endpoint_progress_ratio_max": float(max(ratio)) if finite else None,
                                       "weighted_route_norm_ratio_median": float(np.median(norm_ratio)) if finite else None,
                                       "weighted_route_norm_ratio_max": max(norm_ratio, default=None)}
    return {"observations": len(rows), "positive": int((dots > 0).sum()), "negative": int((dots < 0).sum()),
            "zero": int((dots == 0).sum()), "median_cosine_nonzero_norms": float(np.median(cosines)) if cosines else None,
            "cosines_defined": len(cosines), "first_order_endpoint_progress_under_raw_descent": descent}


def summarize(work):
    fit, labels = (work / k for k in ("evidence-manifest.json", "bridge-block-audit.json"))
    audit = read(labels)
    shared = audit["questions"]
    ordered = sorted(shared, key=lambda q: stable(PROTOCOL + q))
    picked = {q for flag in (True, False) for q in [r for r in ordered if shared[r]["linked"] == flag
               and shared[r]["whole_mention_outside_first"]][:4]}
    assert len(picked) == 8 and audit["training_manifest_sha256"] == digest(fit)
    raw, hashes, reports = [], {}, {}
    for seed in SEEDS:
        path = work / f"route-gradient-{seed}.json"
        data = read(path)
        assert (data["protocol"], data["seed"], data["layers"]) == (PROTOCOL, seed, list(LAYERS))
        assert data["bridge_audit_sha256"] == digest(labels) and data["training_manifest_sha256"] == digest(fit)
        train = read(work / f"train-{seed}-protected-control.json")
        assert data["checkpoint_sha256"] == train["source_checkpoint_sha256"] and data["gpu"] == train["gpu"]
        rows = data["observations"]
        assert len(rows) == 16 and {(r["id"], r["expected"]) for r in rows} == {(q, o) for q in picked for o in (0, 1)}
        for r in rows:
            assert len(r["adapter_groups"]) == 4 and r["linked"] == shared[r["id"]]["linked"]
            assert min(r["endpoint_loss"], r["route_loss"]) >= 0
            assert set(r["route_hit_by_layer"]) == {str(i) for i in LAYERS}
            assert all(0 <= v <= 1 for v in r["route_hit_by_layer"].values())
        raw.extend(rows)
        hashes[path.stem] = digest(path)
        reports[str(seed)] = geometry([r["gradient"] for r in rows])
    subsets = {}
    for group, flag in (("all", None), ("linked", True), ("unlinked", False)):
        rows = [r for r in raw if flag is None or r["linked"] == flag]
        subsets[group] = {"whole_adapter": geometry([r["gradient"] for r in rows]),
                          "by_adapter_group": [geometry([r["adapter_groups"][i] for r in rows]) for i in range(4)],
                          "mean_initial_hit_fraction": {str(i): float(np.mean([r["route_hit_by_layer"][str(i)] for r in rows]))
                                                        for i in LAYERS}}
    return {"protocol": PROTOCOL, "bridge_audit_sha256": digest(labels), "training_manifest_sha256": digest(fit),
            "holdout": False, "distinct_training_questions": len(picked), "raw_sha256": hashes,
            "endpoint_weight_for_progress_replay": LOSS_WEIGHT, "by_seed": reports, "subsets": subsets}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    write_json(args.output, summarize(args.work))
