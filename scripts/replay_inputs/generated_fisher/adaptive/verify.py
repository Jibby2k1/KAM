#!/usr/bin/env python3
"""Recompute the adaptive Fisher selection and timing decisions from receipts."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import median


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def paired(first, second, plan):
    changes = [a-b for a,b in zip(first, second, strict=True)]
    delta = median(changes)
    mad = median(abs(d-delta) for d in changes)
    positive = sum(d > 0 for d in changes)
    fraction = delta / median(first)
    return {"median_saving_us": delta, "paired_saving_mad_us": mad, "positive_blocks": positive,
            "fraction_of_exact_median": fraction,
            "clears_jitter": positive >= plan["positive_blocks_min"] and delta > plan["paired_MAD_multiplier"] * mad,
            "clears_practical_fraction": fraction >= plan["paired_speed_min_clear_w256"]}


def quality(stats, protocol):
    return (stats["ld08_overlap"] >= protocol["accuracy"]["overlap_min_clear"] and
            stats["normalized_invariance_residual"] <= protocol["accuracy"]["invariance_residual_max_clear"])


def verify_history(receipt, knobs, plan):
    trace = receipt["trial_history"]
    assert [item["range_steps"] for item in trace] == list(range(2, 2 + len(trace)))
    assert trace[-1]["range_steps"] <= knobs["max_range_steps"]
    columns = plan["subspace_rank"] + plan["oversampling"]
    cert = plan["certificate"]
    checked = sum("complement_upper_bound" in item for item in trace)
    assert receipt["operator_columns"] == (len(trace) + 2) * columns + checked * cert["gaussian_columns"] * cert["complement_powers"]
    if receipt["decision"] == "accepted":
        final = trace[-1]
        assert final["decision"] == "accepted"
        assert final["relative_residual"] <= knobs["residual_cutoff"]
        assert final["conditional_separation"] == final["min_returned_ritz"] - final["complement_upper_bound"]
        assert final["conditional_projector_error_upper"] <= sqrt(1 - plan["accuracy"]["overlap_min_clear"])
    else:
        assert receipt["decision"] == "exact_fallback"
        assert trace[-1]["decision"] == receipt["fallback_reason"] != "accepted"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not __debug__:
        p.error("the verification requires active assertions")
    root = Path(__file__).parent
    protocol_path = root / "protocol.json"
    plan = json.loads(protocol_path.read_bytes())
    paths = {kind: args.work / filename for kind,filename in (("calibration", "calibration.json"),
                                                              ("manifest", "confirmation-manifest.json"),
                                                              ("result", "confirmation.json"))}
    calibration, manifest, result = [json.loads(paths[name].read_bytes()) for name in ("calibration", "manifest", "result")]
    selected = manifest["knobs"]
    assert sha(protocol_path) == calibration["protocol_sha256"] == manifest["protocol_sha256"]
    assert sha(root / "adaptive.py") == calibration["runner_sha256"] == manifest["runner_sha256"]
    assert sha(paths["calibration"]) == manifest["calibration_sha256"]
    assert sha(paths["manifest"]) == result["manifest_sha256"]
    assert calibration["parent_negative_result_sha256"] == plan["parent_negative_result_sha256"]
    assert len(calibration["input_hashes"]) == 27 and len(manifest["fresh_input_hashes"]) == 24
    assert not set(calibration["input_hashes"].values()) & set(manifest["fresh_input_hashes"].values())
    eligible = []
    for grid in calibration["grid"]:
        assert set(grid["cells"]) == set(calibration["input_hashes"])
        assert sum(cell["solver"]["operator_columns"] for cell in grid["cells"].values()) == grid["total_operator_columns"]
        for cell in grid["cells"].values():
            verify_history(cell["solver"], grid["config"], plan)
        clear = sum(row["solver"]["decision"] == "accepted" and quality(row["readout"], plan)
                    for name,row in grid["cells"].items() if "-clear-" in name)
        fallback = sum(row["solver"]["decision"] == "exact_fallback"
                       for name,row in grid["cells"].items() if "-clear-" not in name)
        assert grid["clear_accepted_and_within_tolerance"] == clear
        assert grid["unresolved_exact_fallbacks"] == fallback
        assert grid["passed"] == (clear == 9 and fallback == 18)
        if grid["passed"]:
            knobs = grid["config"]
            eligible.append((grid["total_operator_columns"], knobs["max_range_steps"], knobs["residual_cutoff"]))
    assert calibration["calibration_passed"] == bool(eligible)
    if eligible:
        _, max_steps, cutoff = min(eligible)
        assert selected["max_range_steps"] == max_steps and selected["residual_cutoff"] == cutoff
    assert selected == calibration["selected"] == result["selected"]

    arms = plan["arms"]
    solver = arms[-1]
    required_orders = Counter(list(permutations(arms)) * 2)
    assert set(result["results"]) == set(manifest["fresh_input_hashes"])
    assert all(pool["num_threads"] == plan["timing"]["blas_threads"] for pool in result["threadpools"])
    assert result["allocator_check"]["observed_tracked_bytes"] >= result["allocator_check"]["expected_array_bytes"]
    fallbacks, accepted, gate, maximum_error = {}, {}, [], 0.0
    for key,row in result["results"].items():
        assert Counter(map(tuple, row["balanced_orders"])) == required_orders
        for mode,raw in (("wall", "wall_samples_us"), ("cpu", "process_cpu_samples_us")):
            values = row[raw]
            assert set(values) == set(arms)
            assert all(len(seconds) == plan["timing"]["balanced_blocks"] and all(isfinite(t) and t > 0 for t in seconds)
                       for seconds in values.values())
            assert row[f"paired_{mode}_savings"] == {arm: paired(values[arm], values[solver], plan["timing"]) for arm in arms[:-1]}
        peaks = row["tracked_peak_bytes"]
        for trace in peaks.values():
            assert len(trace["samples"]) == plan["memory"]["untimed_trace_repetitions"] and trace["median"] == median(trace["samples"])
        item = row["numerical"]
        method = item["adaptive"]
        verify_history(method, selected, plan)
        maximum_error = max(maximum_error, max(item["operator_errors"].values()))
        resolved = item["rank_four_identified_at_registered_scale"]
        if method["decision"] == "accepted":
            accepted[key] = method["trial_history"][-1]
            certified = method["accepted_certificate_verified_against_exact"]
            assert certified == (method["accepted_exact_complement_lambda_max"] <= accepted[key]["complement_upper_bound"] + 1e-12 and
                                 item["checks"][solver]["4"]["normalized_projector_distance"] <= accepted[key]["conditional_projector_error_upper"] + 1e-12)
        else:
            fallbacks[key] = method["fallback_reason"]
            certified = True
        numerical_pass = (quality(item["checks"][solver]["4"], plan) if resolved else key in fallbacks) and certified
        assert item["numeric_pass"] == numerical_pass
        if key.startswith("384-wide_gap-"):
            practical = numerical_pass and all(cell["clears_jitter"] and cell["clears_practical_fraction"]
                                               for cell in row["paired_wall_savings"].values())
            practical = practical and all(peaks[solver]["median"] <= peaks[arm]["median"] for arm in arms[:-1])
            assert row["wide_w384_practical_pass"] == practical
            gate.append(practical)
    assert maximum_error <= plan["accuracy"]["operator_rel_error_max"] and len(gate) == 2
    assert result["fallback_counts"] == Counter(fallbacks.values())
    numerical = all(row["numerical"]["numeric_pass"] for row in result["results"].values())
    all_wide = not any("-wide_gap-" in key for key in fallbacks)
    assert result["numerical_gate_pass"] == numerical and result["all_wide_gaps_accepted"] == all_wide
    assert result["wide_gap_acceleration_claim_gate"] == (all(gate) and numerical and all_wide)
    check = {"calibration_eligible": len(eligible), "selected": selected, "confirmed_cases": 24,
             "verified_operator_max_error": maximum_error, "exact_fallback_cases": fallbacks,
             "accepted_cases": sorted(accepted), "numerical_gate": numerical,
             "wide_gap_acceleration_claim_gate": result["wide_gap_acceleration_claim_gate"],
             "sha256": {name: sha(path) for name,path in paths.items()}}
    with args.output.open("x") as output:
        output.write(json.dumps(check, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
