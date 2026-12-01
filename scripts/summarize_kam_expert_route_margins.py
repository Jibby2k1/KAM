#!/usr/bin/env python3
"""Summarize LD00-E007 membership gaps, retaining order-statistic censoring."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


PROTOCOL = "kam-ld00-indexed-training-gap-readout-v1"
SOURCE_PROTOCOL = "kam-ld00-expert-path-localization-v1"
THRESHOLDS = (.001, .01, .025, .05, .1)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def below_bounds(n, lower_median, minimum, threshold):
    if n == 0:
        return 0, 0
    assert minimum <= lower_median
    if minimum > threshold:
        return 0, 0
    rank = (n+1)//2
    return (rank, n) if lower_median <= threshold else (0, rank-1)


def changed_at_or_above(n, lower_median, minimum, threshold):
    if n == 0:
        return 0
    if minimum >= threshold:
        return n
    if lower_median >= threshold:
        return n-(n+1)//2+1
    return 0


def aggregate(cells):
    assert all(c["membership_changed"]+c["order_only"] <= c["tokens"] for c in cells)
    total = sum(c["tokens"] for c in cells)
    count = sum(c["membership_changed"] for c in cells)
    order = sum(c["order_only"] for c in cells)
    observations = [(c["baseline_median_gap_with_membership_change"],
                     c["baseline_median_gap_without_membership_change"]) for c in cells if c["membership_changed"]]
    assert all(lo is not None and hi is not None for lo, hi in observations)
    thresholds = {}
    for threshold in THRESHOLDS:
        bounds, above = {}, 0
        for group in ("with", "without"):
            possible = []
            for c in cells:
                hits, n = c["membership_changed"], c["tokens"]
                group_n = hits if group == "with" else n-hits
                m = c[f"baseline_median_gap_{group}_membership_change"]
                minimum = c["baseline_minimum_gap"]
                possible.append(below_bounds(group_n, m, minimum, threshold))
                if group == "with":
                    above += changed_at_or_above(group_n, m, minimum, threshold)
            bounds[group] = [sum(x) for x in zip(*possible, strict=True)]
        thresholds[str(threshold)] = {
            "changed_margin_at_most_count_bounds": bounds["with"],
            "unchanged_margin_at_most_count_bounds": bounds["without"],
            "changed_margin_at_least_count_lower_bound": above,
            "fraction_changed_requiring_score_displacement_span_at_least_threshold_lower_bound": above/count if count else None,
        }
    return {"batch_layer_cells": len(cells), "token_layer_decisions": total, "changed": count, "order_only": order,
            "changed_fraction": count/total, "order_only_fraction": order/total,
            "cells_with_changes": len(observations), "cells_changed_median_smaller_than_unchanged": sum(lo<hi for lo,hi in observations),
            "unweighted_median_across_changed_cells": {"changed_group": median(lo for lo,_ in observations),
                                                        "unchanged_group": median(hi for _,hi in observations),
                                                        "per_cell_changed_to_unchanged_ratio": median(lo/hi for lo,hi in observations)} if observations else None,
            "per_cell_changed_median_range": [min(lo for lo,_ in observations),max(lo for lo,_ in observations)] if observations else None,
            "per_cell_unchanged_median_range": [min(hi for _,hi in observations),max(hi for _,hi in observations)] if observations else None,
            "any_reference_minimum_gap": min(c["baseline_minimum_gap"] for c in cells),
            "threshold_bounds": thresholds}


def read_source(outcomes, lock, published_summary):
    manifest = json.loads(lock.read_text())
    summary = json.loads(published_summary.read_text())
    manifest_hash = digest(lock)
    if (manifest["protocol"] != SOURCE_PROTOCOL or summary["protocol"] != SOURCE_PROTOCOL + "-summary"
            or summary["manifest_sha256"] != manifest_hash):
        raise ValueError("The E007 manifest and published summary do not match.")
    raw = json.loads(gzip.decompress(outcomes.read_bytes()))
    receipt_hashes = {name: sha256(body.encode("utf-8")).hexdigest() for name, body in raw.items()}
    if receipt_hashes != summary["raw_sha256"]:
        raise ValueError("The archived E007 receipt hashes do not match the published summary.")
    document = json.loads(raw["localization"])
    if document["protocol"] != SOURCE_PROTOCOL or document["manifest_sha256"] != manifest_hash:
        raise ValueError("The localization receipt does not match the E007 manifest.")
    for name, checksum in document["graph_receipts_sha256"].items():
        receipt = f"graph-{name}"
        graph = json.loads(raw[receipt])
        if (receipt_hashes[receipt] != checksum or graph["arm"] != name
                or graph["protocol"] != SOURCE_PROTOCOL or graph["manifest_sha256"] != manifest_hash):
            raise ValueError(f"The archived {name} graph receipt does not match the localization receipt.")
    provenance = {"input_localization_sha256": receipt_hashes["localization"],
                  "input_manifest_sha256": manifest_hash,
                  "input_outcomes_archive_sha256": digest(outcomes),
                  "input_published_summary_sha256": digest(published_summary)}
    return document, manifest, summary, provenance


def analyze(outcomes, lock, published_summary):
    document, manifest, parent_summary, provenance = read_source(outcomes, lock, published_summary)
    data = document["graph_checkpoint_heldout_trace"]
    if sorted(map(int, data)) != manifest["ages"] or data.keys() != parent_summary["trace"].keys():
        raise ValueError("The archived and published checkpoint ages differ.")
    summary = {}
    for age in sorted(data, key=int):
        rows = data[age]
        control = rows["advanced_repeat"]["each_batch_and_layer_route_changes"]
        assert len(control) == 8 and all(len(pair)==2 for pair in control)
        for batch in control:
            assert all(c["tokens"]==5120 and c["membership_changed"]==c["order_only"]==0 for c in batch)
        summary[age] = {}
        for method, row in rows.items():
            batches = row["each_batch_and_layer_route_changes"]
            assert all(c["tokens"]==r["tokens"] and c["baseline_minimum_gap"]==r["baseline_minimum_gap"]
                       for b,br in zip(batches,control,strict=True) for c,r in zip(b,br,strict=True))
            combined = aggregate([cell for batch in batches for cell in batch])
            registered = parent_summary["trace"][age][method]
            if (combined["token_layer_decisions"], combined["changed"], combined["order_only"]) != (
                    registered["tokens"], registered["membership_changed"], registered["order_only"]):
                raise ValueError(f"Routing counts disagree with the published summary at {age}/{method}.")
            summary[age][method] = {
                "all_layers": combined,
                "each_layer": {str(j+1): aggregate([batch[j] for batch in batches]) for j in range(2)},
                "frozen_alternative_forward_log_probability_max_abs": row["alternative_operator_at_reference_weights"]["max_abs"],
                "native_log_probability_max_abs": row["native_vs_advanced"]["max_abs"],
                "reorder_only_log_probability_max_abs": row["reorder_unchanged_sets_vs_free_common_operator"]["max_abs"],
            }
    return {"protocol": PROTOCOL, **provenance,
            "method": "Deterministic counts or partial-identification bounds within the reused fixed width-80 association panel. Each stratified Torch median is the lower order statistic for an even-sized sample.",
            "scope": "Seed 917611 was selected for high prior drift. Token-layer calls share examples and training paths. No bootstrap interval, pool-level median, AUC or threshold risk estimate is inferable from these cell summaries.",
            "fixed_topk_assumption": "On common finite support with exact top-4, actual membership change implies reference boundary gap <= oscillation of realized displacement across candidate scores. The two values have the same score units; a log-probability change cannot substitute for score displacement.",
            "by_checkpoint": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outcomes", type=Path, help="Published E007 compressed outcomes archive")
    parser.add_argument("manifest", type=Path, help="Published E007 protocol manifest")
    parser.add_argument("summary", type=Path, help="Published E007 summary with signed receipt hashes")
    parser.add_argument("output", type=Path, help="Destination for the route-margin readout")
    args = parser.parse_args()
    result = analyze(args.outcomes, args.manifest, args.summary)
    result["analysis_sha256"] = digest(Path(__file__))
    args.output.write_text(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n")
