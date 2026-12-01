#!/usr/bin/env python3
"""Recompute the frozen Fisher timing and fidelity decisions from aggregate logs."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import mean, median


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def close(left, right):
    assert math.isclose(left, right, abs_tol=1e-12, rel_tol=1e-12), (left, right)


def recompute_timing(old_values, new_values, specification):
    savings = [baseline - treatment for baseline, treatment in zip(old_values, new_values, strict=True)]
    mid = median(savings)
    mad = median(abs(value - mid) for value in savings)
    fraction = mid / median(old_values)
    wins = sum(value > 0 for value in savings)
    eligible = (fraction >= specification["min_paired_wall_and_cpu_fraction"] and
                mid > specification["paired_mad_multiplier"] * mad and
                wins >= specification["minimum_positive_blocks"])
    return median(old_values), median(new_values), mid, mad, fraction, wins, eligible


def confirm_timing(section, protocol, known_inputs):
    raw = section["raw"]
    base, original, candidate = protocol["arm_order"]
    timing = protocol["timing"]
    log_keys = set(known_inputs)
    assert set(section["numeric"]) == log_keys
    assert Counter(tuple(x["arms"]) for x in section["balanced_orders"]) == Counter({p: 2 for p in permutations(raw)})
    for block in section["balanced_orders"]:
        assert len(block["cases"]) == len(log_keys) and set(block["cases"]) == log_keys
    for row in raw.values():
        assert len(row["wall_us"]) == len(row["process_cpu_us"]) == timing["repetitions"]
        assert len(row["tracked_peak_bytes"]) == protocol["memory"]["trace_repetitions"]
        for key in ("case_wall_us", "case_cpu_us"):
            assert set(row[key]) == log_keys and all(len(x) == timing["repetitions"] for x in row[key].values())
        assert min(row["wall_us"]) > 0 and min(row["process_cpu_us"]) > 0

    decision = True
    decisions_and_values = {}
    accepted = [case for case, row in section["numeric"].items() if row["candidate"]["decision"] == "accepted"]
    rejected = [case for case in log_keys if case not in set(accepted)]
    for method in (original, candidate):
        decisions_and_values[method] = {}
        for clock, case_clock in (("wall_us", "case_wall_us"), ("process_cpu_us", "case_cpu_us")):
            compared = recompute_timing(raw[base][clock], raw[method][clock], timing)
            recorded = section["all_case_paired_effects"][method][clock]
            fields = ("exact_median_us", "alternative_median_us", "paired_saving_us", "paired_saving_mad_us",
                      "paired_saving_fraction", "positive_blocks", "passes_latency_gate")
            for field, recomputed in zip(fields, compared, strict=True):
                if isinstance(recomputed, bool):
                    assert recorded[field] is recomputed
                else:
                    close(recorded[field], recomputed)
            decisions_and_values[method][clock] = recorded
            if method == candidate:
                branch = section["candidate_mix_clock_branch_costs"][case_clock]
                pair_per_case = {case: recompute_timing(raw[base][case_clock][case], raw[method][case_clock][case], timing)[2]
                                 for case in log_keys}
                benefit = mean(pair_per_case[case] for case in accepted)
                penalty = -mean(pair_per_case[case] for case in rejected)
                frac = penalty / (benefit + penalty)
                for case, saving in pair_per_case.items():
                    close(branch["paired_case_savings_us"][case], saving)
                close(branch["accepted_mean_paired_saving_us"], benefit)
                close(branch["fallback_mean_paired_overhead_us"], penalty)
                close(branch["acceptance_fraction_for_break_even"], frac)
                decision &= compared[-1]
    peaks = {name: median(stats["tracked_peak_bytes"]) for name, stats in raw.items()}
    memory_ratio = peaks[candidate] / peaks[base]
    assert peaks == section["tracked_peak_medians_bytes"]
    decision &= memory_ratio <= protocol["memory"]["maximum_all_case_peak_ratio_for_gate"]
    assert decision is section["local_width_practical_gate"]
    close(len(accepted) / len(log_keys), section["candidate_mix_acceptance_fraction"])
    return {"pairing": decisions_and_values, "candidate_peak_ratio": memory_ratio, "practical_gate": decision}


def confirm_numerics(cells):
    counts = Counter()
    errors, overlaps, residuals = [], [], []
    fallback_columns = Counter()
    for name, cell in cells.items():
        assert cell["numerical_pass"]
        errors.extend(cell["operator_relative_errors"].values())
        before, after = cell["unchanged"], cell["candidate"]
        flags = cell["audit_flags"]
        counts["cells"] += 1
        if "wide_gap" in name:
            counts["wide"] += 1
            assert before["decision"] == after["decision"] == "accepted"
        assert not cell["false_early_fallback"]
        if after["decision"] == "accepted":
            counts["accepted"] += 1
            assert before == after and cell["rank_four_identified"]
            assert flags["bitwise_unchanged_acceptance"] and flags["realized_complement_audit"]["valid"]
            overlaps.append(cell["subspace_checks"]["ld08_overlap"])
            residuals.append(cell["subspace_checks"]["normalized_invariance_residual"])
        else:
            counts["bitwise_equal_exact_fallbacks"] += 1
            assert before["decision"] == after["decision"] == "exact_fallback" and flags["bitwise_factor_fallback"]
            fallback_columns["original"] += before["operator_columns"]
            fallback_columns["early_rule"] += after["operator_columns"]
            if after["fallback_reason"] == "first_ritz_ratio_exact_fallback":
                counts["fall_backs_triggered_early"] += 1
                first, = after["trial_history"]
                assert first["range_steps"] == 2 and first["initial_ritz_fifth_to_fourth"] >= .5
                assert after["operator_columns"] == 36
            else:
                assert before == after
    assert max(errors) <= 1e-12 and min(overlaps) >= .999 and max(residuals) <= .01
    return {"counts": dict(counts), "relative_operator_error_max": max(errors), "accepted_overlap_min": min(overlaps),
            "accepted_normalized_residual_max": max(residuals), "fallback_operator_columns": dict(fallback_columns)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("verification requires active assertions")
    root = args.root
    work = args.work if args.work else root / "run"
    protocol, lock, summary = [load(p) for p in (root / "protocol.json", work / "manifest.json", work / "summary.json")]
    assert digest(root / "protocol.json") == lock["protocol_sha256"]
    assert digest(root / "development-traces.json") == lock["development_traces_sha256"]
    assert digest(root / "failfast.py") == lock["runner_sha256"]
    assert digest(work / "manifest.json") == summary["manifest_sha256"]
    assert summary["all_case_numerical_pass"]
    assert summary["allocator_calibration"]["traced_peak_bytes"] >= summary["allocator_calibration"]["expected_array_bytes"]
    inputs = lock["confirmation_inputs_sha256"]
    assert len(inputs) == len(set(inputs.values())) == 24
    width_reports = {}
    for width, section in summary["results"].items():
        known = [key for key in inputs if key.split("-", maxsplit=1)[0] == width]
        timing = confirm_timing(section, protocol, known)
        width_reports[width] = {**confirm_numerics(section["numeric"]), **timing}
    assert set(width_reports) == {str(k) for k in protocol["widths"]}
    assert width_reports["384"]["practical_gate"] is summary["width_384_equal_mix_gate_pass"]
    print(json.dumps({"verified_protocol": protocol["protocol"], "input_cases": len(inputs), "widths": width_reports,
                      "input_receipt_sha256": digest(work / "summary.json")}, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
