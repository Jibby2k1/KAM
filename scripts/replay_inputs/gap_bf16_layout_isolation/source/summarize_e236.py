"""Verify three aggregate-only E236 terminal receipts and registered scopes."""

from argparse import ArgumentParser
from math import ceil, isfinite
from pathlib import Path

from common import checked, digest, key, require, write
from serve_e236 import design_e236

FACTORS = ("padding_width_only", "batch_B8_to_B1", "batch_B8_to_B16", "row_placement_only", "full_only_assembly")


def verify_metric(v, size, lock, raw=False):
    require(type(v["compared"]) is int and v["compared"] == size and v["eligible"] == bool(size), "wrong factor denominator")
    if size == 0:
        require(v["practical_threshold_passed"] is False, "empty factor had a promoted practical result")
        return
    fields = ["decision_sign_or_tie_changes", "old_margin_ties", "new_margin_ties", "exact_margin_matches"]
    numbers = ["max_classwise_nll_shift", "max_absolute_signed_margin_shift"]
    if raw:
        fields += ["exact_two_column_bitwise_matches"]
        numbers += ["max_absolute_label_logit_shift"]
    require(all(type(v[k]) is int and 0 <= v[k] <= size for k in fields)
            and all(isfinite(v[k]) and v[k] >= 0 for k in numbers), "factor metric out of range")
    pass_rule = (v["decision_sign_or_tie_changes"] / size <= lock["decision_mismatch_fraction_gate"]
                 and v["max_classwise_nll_shift"] <= lock["classwise_nll_gate"])
    require(v["practical_threshold_passed"] is pass_rule, "factor practical decision does not replay")


def summarize(a):
    cfg, _, roster, lock, public = design_e236()
    expect = [key(cfg["checkpoints"][i]) for i in lock["checkpoint_indices"]]
    elapsed = lock["limits"]
    buckets = [int(n) for n in public["width_buckets"].values()]
    full_batches = sum(n // 8 for n in buckets)
    all_batches = sum(ceil(n/8) for n in buckets)
    rotated = sum((n // 8) * 8 + ((n % 8) if n % 8 and lock["rotation"] % (n % 8) else 0) for n in buckets)
    fixed = {"batch_B8_to_B1": full_batches, "batch_B8_to_B16": full_batches * 8,
             "row_placement_only": rotated, "full_only_assembly": lock["presentations"]}
    outcomes = {}
    for path, pin in a.terminal:
        path = Path(path)
        terminal = checked(path, pin)
        tag = terminal["tag"]
        require(tag in expect and tag not in outcomes and terminal["study"] == lock["study"]
                and terminal["source_sha256"] == lock["base_role_source_sha256"]
                and terminal["historical_e209_score_sha256"] == lock["historical_e209_score_sha256"], "wrong checkpoint terminal or custody")
        status = terminal["status"]
        if status == "generated-resource-stop":
            admit = checked(path.parent / "generated-admission.json", terminal["admission_sha256"])
            require(admit["go"] is False and admit["wire_opened"] is False, "resource stop should precede native access")
            outcomes[tag] = {"status": status, "terminal_sha256": pin, "generated": admit}
            continue
        require(status in ("sealed-complete", "historical-reference-mismatch"), "unrecognized terminal disposition")
        aggregate = checked(path.parent / "aggregate.json", terminal["aggregate_sha256"])
        require(aggregate["tag"] == tag and aggregate["study"] == lock["study"] and aggregate["runtime"] == cfg["runtime"]
                and aggregate["labels_or_directions_opened"] is False and aggregate["per_case_values_written"] is False
                and aggregate["source_sha256"] == lock["base_role_source_sha256"]
                and aggregate["adapter_sha256"] == roster[tag]["adapter_sha256"], "wrong aggregate or source-only scope")
        reference = aggregate["complete_baseline_raw_comparison"]
        verify_metric(reference, lock["presentations"], lock, raw=True)
        passed = reference["exact_two_column_bitwise_matches"] == lock["presentations"]
        require((status == "sealed-complete") is passed and aggregate["native_factor_evaluated"] is passed,
                "historical strict reference decision changed")
        if passed:
            require(aggregate["number_original_batches"] == all_batches
                    and 0 < terminal["elapsed_seconds"] <= elapsed["application_s"], "native runtime or work units changed")
            all_modes = aggregate["factor_outcomes"]
            require(set(all_modes) == set(FACTORS), "factor replay roster changed")
            for factor, v in all_modes.items():
                scope = v["treated_views"]
                size = fixed.get(factor, scope["compared"])
                require(factor in fixed or 0 <= size <= lock["rows"], "propagation exceeded one promoted view per case")
                verify_metric(scope, size, lock, raw=True)
                pooled = v.get("all_case_mirror_pool_using_original_fallback")
                if factor == "batch_B8_to_B1":
                    require(pooled is None, "B1 focal subset promoted to a complete paired policy")
                else:
                    verify_metric(pooled, lock["rows"], lock)
            m = aggregate["assembly_paired_resource"]
            h = m["timing"]["host"]
            bit_exact = all_modes["full_only_assembly"]["treated_views"]["exact_two_column_bitwise_matches"] == lock["presentations"]
            gate = (bit_exact and h["p95_no_regression"]
                    and h["paired_work_unit_conditional_95"][0] > lock["assembly_host_saving_lower_95_gate"])
            require(m["material_safe_assembly_speedup"] is gate and m["candidate_label_columns_held_exact"] is bit_exact
                    and m["work_units"] == all_batches, "full-assembly timing gate changed")
        outcomes[tag] = {"status": status, "terminal_sha256": pin, "aggregate_sha256": terminal["aggregate_sha256"],
                         "data": aggregate}
    require(set(outcomes) == set(expect), "partial selected checkpoint receipt set")
    summary = {"study": lock["study"], "aggregate_only": True, "all_three_selected_models": True,
               "source_role_rows": lock["rows"], "original_historical_batch_count": all_batches,
               "expected_full_B8_batches": full_batches, "checkpoint_order": expect, "checkpoints": outcomes,
               "registered_digest_sha256": digest(Path(__file__).parent / "SCORE_LOCK_E236.json")}
    print("E236 sealed section summary", write(a.output, summary, sync=True))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--terminal", nargs=2, action="append", metavar=("PATH", "SHA256"), required=True)
    p.add_argument("--output", type=Path, required=True)
    summarize(p.parse_args())
