#!/usr/bin/env python3
"""Estimate precision for feasible balanced and natural HotpotQA panels."""
import argparse
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from analyze_kam_followup_design import archive, read, retrieval
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json

PROTOCOL = "kam-hotpot-stratified-power-v1"
ALPHA = .05
POWER = .80


def power(cohorts, counts, weights):
    variance = sum(weight ** 2 * cohort["variance"] / count
                   for cohort, count, weight in zip(cohorts, counts, weights, strict=True))
    normal = NormalDist()
    se = math.sqrt(variance)
    critical = normal.inv_cdf(1 - ALPHA / 2)
    threshold = (critical + normal.inv_cdf(POWER)) * se
    true_effect = .05 / se
    chance = normal.cdf(true_effect - critical) + normal.cdf(-true_effect - critical)
    return {"counts": counts, "weights": weights, "standard_error": se,
            "effect_for_80_percent_power": threshold, "power_at_five_points": chance,
            "pilot_effect_at_target_mix": sum(c["delta"] * w for c, w in zip(cohorts, weights, strict=True))}


def summarize(repo, capacity_override=None):
    hot = repo / "results" / "general_benchmarks_long_hotpot"
    layer = repo / "results" / "general_benchmarks_layer_budget"
    manifest = hot / "hotpot-manifest.json"
    flash = hot / "outcomes.json.gz"
    selected = layer / "outcomes.json.gz"
    capacity = capacity_override if capacity_override is not None else hot / "replication-capacity.json"
    rows = read(manifest)["fixture"]["8192"]["questions"]
    assert len({r["family"] for r in rows}) == len(rows) == 128
    a = retrieval(archive(flash), "8192", "hotpot", "flash", rows)
    b = retrieval(archive(selected), "8192", "layer-budget", "output-selected", rows, field="hotpot")
    means = (b.astype(np.int8) - a).mean(axis=0)
    linked = np.array([x["anchored_foil"] for x in rows])
    groups = []
    for flag in (True, False):
        values = means[linked == flag]
        assert len(values) == 64
        groups.append({"linked": flag, "independent_families": len(values),
                       "delta": float(values.mean()), "variance": float(values.var(ddof=1))})
    available = read(capacity)["counts"]
    additional = available["strict_balanced_additional"]["feasible_linked"]
    natural = available["strict_natural_mix_additional"]
    natural_counts = [natural["feasible_linked"], natural["feasible_unlinked"]]
    assert natural["solver_optimal"] and available["strict_balanced_additional"]["solver_optimal"]
    inputs = {"pilot_manifest": manifest, "flash_outcomes": flash,
              "selected_outcomes": selected, "capacity": capacity}
    designs = {
        "staged_balanced": power(groups, [128, 128], [.5, .5]),
        "staged_plus_additional_balanced": power(groups, [128 + additional] * 2, [.5, .5]),
        "additional_natural_mix": power(groups, natural_counts, [n / sum(natural_counts) for n in natural_counts]),
        "additional_natural_sample_for_balanced_target": power(groups, natural_counts, [.5, .5]),
    }
    if "both_shards_balanced_additional" in available:
        balanced = available["both_shards_balanced_additional"]
        natural = available["both_shards_natural_mix_additional"]
        assert balanced["solver_optimal"] and natural["solver_optimal"]
        n_linked = 128 + balanced["feasible_linked"]
        counts = [natural["feasible_linked"], natural["feasible_unlinked"]]
        designs["both_shards_plus_staged_balanced"] = power(groups, [n_linked, n_linked], [.5, .5])
        designs["both_shards_additional_natural_mix"] = power(groups, counts, [n / sum(counts) for n in counts])
    return {"protocol": PROTOCOL, "target_power": POWER, "two_sided_alpha": ALPHA,
            "pilot": groups, "input_digests": {name: digest(path) for name, path in inputs.items()},
            "designs": designs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.repository, args.capacity))
