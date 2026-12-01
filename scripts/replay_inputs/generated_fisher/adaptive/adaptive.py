#!/usr/bin/env python3
"""Calibrate and confirm a residual- and separation-gated Fisher solver."""

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
from itertools import product
import json
from math import erf, sqrt
import os
from pathlib import Path
import platform
import sys
import tracemalloc

import numpy as np


PLAN_SHA = "af7400acf72e8a00e8fe14809605ab48e16073a7de737b84f7a8ea6d2c1abcb4"


def digest(data):
    return sha256(data).hexdigest()


def write(path, value):
    encoded = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x") as output:
        output.write(encoded)


def pinned(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"fingerprint mismatch at {path}")
    return data


def load_parent(root, plan):
    protocol = json.loads(pinned(root / "protocol.json", plan["parent_protocol_sha256"]))
    manifest = json.loads(pinned(root / "run-v2/manifest.json", plan["parent_manifest_sha256"]))
    original = json.loads(pinned(root / "run-v2/summary.json", plan["parent_negative_result_sha256"]))
    assert not original["clear_w256_practical_gate"] and not original["all_clear_numeric_fidelity"]
    assert original["manifest_sha256"] == plan["parent_manifest_sha256"]
    path = root / "benchmark.py"
    pinned(path, plan["parent_runner_sha256"])
    spec = importlib.util.spec_from_file_location("fisher_v1", path)
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(module)
    return module, protocol, manifest


def orthogonal_complement(basis, panel):
    return panel - basis @ (basis.T @ panel)


def complement_bound(prior, factor, basis, plan, entropy):
    spec = plan["certificate"]
    draws = np.random.default_rng(np.random.SeedSequence(entropy))
    probes = draws.standard_normal((basis.shape[0], spec["gaussian_columns"]))
    image = orthogonal_complement(basis, probes)
    for _ in range(spec["complement_powers"]):
        image = orthogonal_complement(basis, prior.apply_factor(factor, image))
    largest = float(np.linalg.norm(image, axis=0).max()) / spec["gaussian_coordinate_floor"]
    return largest ** (1 / spec["complement_powers"])


def solve(prior, factor, plan, config, range_entropy, certificate_entropy, exact_for_calibration=None):
    top = plan["subspace_rank"]
    returned = plan["common_return_rank"]
    columns = top + plan["oversampling"]
    projected = np.random.default_rng(np.random.SeedSequence(range_entropy)).standard_normal((factor.shape[1], columns))
    work = 0
    for _ in range(2):
        projected = np.linalg.qr(prior.apply_factor(factor, projected), mode="reduced")[0]
        work += columns
    history = []
    reason = None
    for step in range(2, config["max_range_steps"] + 1):
        fq = prior.apply_factor(factor, projected)
        work += columns
        ev, small = prior.leading(projected.T @ fq, returned)
        u = projected @ small
        selected = u[:, :top]
        selected_image = fq @ small[:, :top]
        residual = float(np.linalg.norm(selected_image - selected * ev[:top]))
        relative_residual = residual / float(np.linalg.norm(selected_image))
        ritz_gap = float(ev[top-1] - ev[top])
        budget = plan["accuracy"]["perturbation_relative_budget"]
        attempt = {"range_steps": step, "relative_residual": relative_residual, "residual_frobenius": residual,
                   "min_returned_ritz": float(ev[top-1]), "rank_boundary_ritz_gap": ritz_gap}
        if relative_residual > config["residual_cutoff"]:
            reason = "relative_residual"
        elif ritz_gap <= 2 * budget * float(ev[0]):
            reason = "projected_gap_unresolved"
            attempt["decision"] = reason
            history.append(attempt)
            break
        else:
            bound = complement_bound(prior, factor, selected, plan, [*certificate_entropy, step])
            work += plan["certificate"]["gaussian_columns"] * plan["certificate"]["complement_powers"]
            spacing = float(ev[top-1]) - bound
            upper_scale = float(ev[0]) + residual
            attempt["complement_upper_bound"] = bound
            attempt["conditional_separation"] = spacing
            if spacing <= 2 * budget * upper_scale:
                reason = "exterior_bound_unresolved"
            else:
                angle = residual / (sqrt(top) * spacing)
                attempt["conditional_projector_error_upper"] = angle
                if angle <= sqrt(1 - plan["accuracy"]["overlap_min_clear"]):
                    attempt["decision"] = "accepted"
                    history.append(attempt)
                    return (ev, u), {"decision": "accepted", "trial_history": history, "operator_columns": work}
                reason = "conditional_projector_error"
        attempt["decision"] = reason
        history.append(attempt)
        if step < config["max_range_steps"]:
            projected = np.linalg.qr(fq, mode="reduced")[0]

    exact = prior.leading(factor.T @ factor, returned) if exact_for_calibration is None else exact_for_calibration
    return exact, {"decision": "exact_fallback", "fallback_reason": reason,
                   "trial_history": history, "operator_columns": work}


def threshold_ok(plan, statistics):
    return (statistics["ld08_overlap"] >= plan["accuracy"]["overlap_min_clear"] and
            statistics["normalized_invariance_residual"] <= plan["accuracy"]["invariance_residual_max_clear"])


def configuration(enumeration):
    return dict(zip(("max_range_steps", "residual_cutoff"), enumeration, strict=True))


def case_entropies(plan, width, seed, range_prefix=None):
    prefix = plan["range_rng_entropy_prefix"] if range_prefix is None else range_prefix
    return [prefix, width, seed], [plan["certificate_rng_entropy_prefix"], width, seed]


def calibrate(work, repo, prior, old_plan, old_manifest, plan):
    _, old_overlap = prior.fixed_audit(repo, old_plan)
    grid = plan["calibration_grid"]
    candidates = tuple(product(grid["max_range_steps"], grid["residual_cutoffs"]))
    outcomes = {key: {"config": configuration(key), "cells": {}, "total_operator_columns": 0}
                for key in candidates}
    for width, spectrum, seed in prior.cases(old_plan):
        key = prior.key_for(width, spectrum, seed)
        inputs = prior.fixture(old_plan, width, spectrum, seed)
        assert prior.input_hash(inputs) == old_manifest["input_hashes"][key]
        jacs, p = inputs[:2]
        operator = prior.dense_covariance_operator(jacs, p)
        ref = prior.leading(operator, plan["common_return_rank"])
        factor = prior.centered_factor(jacs, p)
        rng, cert = case_entropies(plan, width, seed, old_plan["range_rng_entropy_prefix"])
        for item in outcomes.values():
            result, audit = solve(prior, factor, plan, item["config"], rng, cert, exact_for_calibration=ref)
            stats = prior.subspace_metrics(operator, result, ref[1], ref[0], plan["subspace_rank"], old_overlap)
            item["cells"][key] = {"readout": stats, "solver": audit}
            item["total_operator_columns"] += audit["operator_columns"]
    for item in outcomes.values():
        clear = [row for key, row in item["cells"].items() if "-clear-" in key]
        other = [row for key, row in item["cells"].items() if "-clear-" not in key]
        item["clear_accepted_and_within_tolerance"] = sum(
            row["solver"]["decision"] == "accepted" and threshold_ok(plan, row["readout"]) for row in clear)
        item["unresolved_exact_fallbacks"] = sum(row["solver"]["decision"] == "exact_fallback" for row in other)
        item["passed"] = (len(clear) == item["clear_accepted_and_within_tolerance"] == 9 and
                          len(other) == item["unresolved_exact_fallbacks"] == 18)
    eligible = [item for item in outcomes.values() if item["passed"]]
    if eligible:
        best = min(eligible, key=lambda row: (row["total_operator_columns"], row["config"]["max_range_steps"],
                                             row["config"]["residual_cutoff"]))
        selected = best["config"]
    else:
        selected = {"max_range_steps": max(grid["max_range_steps"]), "residual_cutoff": min(grid["residual_cutoffs"])}
    write(work / "calibration.json", {"protocol": plan["protocol"], "protocol_sha256": PLAN_SHA,
                                     "runner_sha256": digest(Path(__file__).read_bytes()),
                                     "parent_manifest_sha256": plan["parent_manifest_sha256"],
                                     "parent_negative_result_sha256": plan["parent_negative_result_sha256"],
                                     "calibration_passed": bool(eligible), "selected": selected,
                                     "input_hashes": old_manifest["input_hashes"], "grid": list(outcomes.values())})
    print(json.dumps({"eligible_calibration_cells": len(eligible), "selected": selected}), flush=True)


def confirm_freeze(work, prior, old_manifest, plan):
    calibration_bytes = (work / "calibration.json").read_bytes()
    lock = json.loads(calibration_bytes)
    assert lock["runner_sha256"] == digest(Path(__file__).read_bytes()) and lock["protocol_sha256"] == PLAN_SHA
    fresh = {prior.key_for(w, s, seed): prior.input_hash(prior.fixture(plan, w, s, seed)) for w, s, seed in prior.cases(plan)}
    assert len(fresh) == 24 and not set(old_manifest["input_hashes"].values()) & set(fresh.values())
    write(work / "confirmation-manifest.json", {"protocol": plan["protocol"], "protocol_sha256": PLAN_SHA,
                                              "runner_sha256": lock["runner_sha256"], "knobs": lock["selected"],
                                              "calibration_sha256": digest(calibration_bytes),
                                              "fresh_input_hashes": fresh, "numpy": np.__version__,
                                              "python": platform.python_version()})


def check_numerical(prior, plan, width, spectrum, seed, inputs, methods, old_metrics, old_overlap):
    jacs, p, eigen, complete = inputs
    rng = np.random.default_rng(np.random.SeedSequence([plan["probe_rng_entropy_prefix"], width, seed]))
    probes = rng.standard_normal((width, 8))
    operator = prior.dense_covariance_operator(jacs, p)
    constructed = (complete * eigen) @ complete.T
    factor = prior.centered_factor(jacs, p)
    errors = {"covariance_vs_constructed": prior.relative_error(operator, constructed),
              "factor_gram_vs_constructed": prior.relative_error(factor.T @ factor, constructed),
              "ld08_audit_vs_constructed": prior.relative_error(old_metrics(jacs, p)["fisher"], constructed),
              "matrix_free_products_vs_constructed": prior.relative_error(prior.apply_factor(factor, probes), constructed @ probes)}
    assert max(errors.values()) <= plan["accuracy"]["operator_rel_error_max"]
    top = plan["subspace_rank"]
    ref = methods["dense_covariance_exact"](jacs, p)
    exact_factor = methods["dense_factor_exact"](jacs, p)
    estimate, audit = methods["adaptive_matrix_free"](jacs, p)
    ritz_gap = float(ref[0][top-1] - ref[0][top])
    resolved = ritz_gap > 2 * plan["accuracy"]["perturbation_relative_budget"] * float(ref[0][0])
    assert resolved == (spectrum in ("wide_gap", "mid_gap"))
    cluster = plan["spectra"][spectrum]["comparison_cluster_rank"]
    checks = {name: {str(r): prior.subspace_metrics(operator, result, ref[1], ref[0], r, old_overlap)
                     for r in sorted({top, cluster})}
              for name, result in (("dense_factor_exact", exact_factor), ("adaptive_matrix_free", estimate))}
    cert_valid = None
    if audit["decision"] == "accepted":
        candidate_basis = estimate[1][:, :top]
        complement = orthogonal_complement(candidate_basis, symmetric_right_complement(operator, candidate_basis))
        true_max = float(np.linalg.eigvalsh(prior.symmetric(complement))[-1])
        recorded_upper = audit["trial_history"][-1]["complement_upper_bound"]
        normalized_error = checks["adaptive_matrix_free"][str(top)]["normalized_projector_distance"]
        angle_upper = audit["trial_history"][-1]["conditional_projector_error_upper"]
        cert_valid = (true_max <= recorded_upper + 1e-12 and normalized_error <= angle_upper + 1e-12)
        audit["accepted_exact_complement_lambda_max"] = true_max
        audit["accepted_certificate_verified_against_exact"] = cert_valid
    numeric_pass = ((threshold_ok(plan, checks["adaptive_matrix_free"][str(top)]) if resolved else
                     audit["decision"] == "exact_fallback") and cert_valid is not False)
    return {"operator_errors": errors, "true_rank_boundary_gap": ritz_gap, "rank_four_identified_at_registered_scale": resolved,
            "checks": checks, "adaptive": audit, "numeric_pass": numeric_pass}


def symmetric_right_complement(operator, basis):
    return operator - (operator @ basis) @ basis.T


def confirm_run(work, repo, prior, old_plan, plan):
    old_metrics, old_overlap = prior.fixed_audit(repo, old_plan)
    manifest_bytes = (work / "confirmation-manifest.json").read_bytes()
    locked = json.loads(manifest_bytes)
    assert locked["protocol_sha256"] == PLAN_SHA and locked["runner_sha256"] == digest(Path(__file__).read_bytes())
    calibration = json.loads(pinned(work / "calibration.json", locked["calibration_sha256"]))
    assert calibration["selected"] == locked["knobs"] and locked["numpy"] == np.__version__
    assert locked["python"] == platform.python_version() and len(locked["fresh_input_hashes"]) == 24
    pools = prior.thread_attestation(plan["timing"]["blas_threads"])
    load_before = os.getloadavg()
    tracemalloc.start()
    control = np.empty((64, 64), dtype=np.float64)
    calibration_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert calibration_peak >= control.nbytes
    allocator_check = {"expected_array_bytes": control.nbytes, "observed_tracked_bytes": calibration_peak}
    del control
    results = {}
    for i, (width, spectrum, seed) in enumerate(prior.cases(plan)):
        key = prior.key_for(width, spectrum, seed)
        inputs = prior.fixture(plan, width, spectrum, seed)
        assert prior.input_hash(inputs) == locked["fresh_input_hashes"][key]
        rank = plan["common_return_rank"]
        rng, cert = case_entropies(plan, width, seed)
        methods = {
            "dense_covariance_exact": lambda j,p: prior.dense_covariance_exact(j,p,rank,None),
            "dense_factor_exact": lambda j,p: prior.dense_factor_exact(j,p,rank,None),
            "adaptive_matrix_free": lambda j,p: solve(prior, prior.centered_factor(j,p), plan, locked["knobs"], rng, cert),
        }
        numeric = check_numerical(prior, plan, width, spectrum, seed, inputs, methods, old_metrics, old_overlap)
        wall, cpu, orders = prior.timers(*inputs[:2], methods, plan, i)
        peaks = prior.get_peaks(*inputs[:2], methods, plan["memory"]["untimed_trace_repetitions"])
        exact = plan["arms"][:-1]
        name = plan["arms"][-1]
        wall_pairs, cpu_pairs = [{arm: prior.paired_saving(values[arm], values[name], plan["timing"]) for arm in exact}
                                for values in (wall, cpu)]
        practical = None
        if width == 384 and spectrum == "wide_gap":
            practical = (numeric["numeric_pass"] and
                         all(row["clears_jitter"] and row["clears_practical_fraction"] for row in wall_pairs.values()) and
                         all(peaks[name]["median"] <= peaks[arm]["median"] for arm in exact))
        results[key] = {"numerical": numeric, "wall_samples_us": wall, "process_cpu_samples_us": cpu,
                        "balanced_orders": orders, "tracked_peak_bytes": peaks,
                        "paired_wall_savings": wall_pairs, "paired_cpu_savings": cpu_pairs,
                        "wide_w384_practical_pass": practical}
        print(key, numeric["adaptive"]["decision"], flush=True)
    fallback = Counter(item["numerical"]["adaptive"]["fallback_reason"] for item in results.values()
                       if item["numerical"]["adaptive"]["decision"] == "exact_fallback")
    all_numerical = all(item["numerical"]["numeric_pass"] for item in results.values())
    all_wide_accepted = all(item["numerical"]["adaptive"]["decision"] == "accepted"
                            for key,item in results.items() if "-wide_gap-" in key)
    wide_timing = all(item["wide_w384_practical_pass"] for key,item in results.items() if key.startswith("384-wide_gap-"))
    prob = erf(plan["certificate"]["gaussian_coordinate_floor"] / sqrt(2)) ** plan["certificate"]["gaussian_columns"]
    upper_attempts = len(results) * (locked["knobs"]["max_range_steps"] - 1)
    write(work / "confirmation.json", {"protocol": plan["protocol"], "manifest_sha256": digest(manifest_bytes),
                                      "calibration_passed": calibration["calibration_passed"], "selected": locked["knobs"],
                                      "host": platform.platform(), "threadpools": pools,
                                      "shared_host_load_before": load_before, "shared_host_load_after": os.getloadavg(),
                                      "tracked_peak_includes_native_untracked_blas": False,
                                      "allocator_check": allocator_check,
                                      "per_attempt_nominal_gaussian_failure_upper": prob,
                                      "fresh_confirmation_union_upper_at_maximum_attempts": min(1., upper_attempts * prob),
                                      "numerical_gate_pass": all_numerical, "all_wide_gaps_accepted": all_wide_accepted,
                                      "wide_gap_acceleration_claim_gate": all_numerical and all_wide_accepted and wide_timing,
                                      "fallback_counts": dict(fallback), "results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "freeze-confirmation", "run-confirmation"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("the study requires active assertions")
    plan = json.loads(pinned(Path(__file__).parent / "protocol.json", PLAN_SHA))
    prior, old_plan, old_manifest = load_parent(args.parent, plan)
    prior.thread_attestation(plan["timing"]["blas_threads"])
    args.work.mkdir(parents=True, exist_ok=True)
    if args.action == "calibrate":
        calibrate(args.work, args.repo, prior, old_plan, old_manifest, plan)
    elif args.action == "freeze-confirmation":
        confirm_freeze(args.work, prior, old_manifest, plan)
    else:
        confirm_run(args.work, args.repo, prior, old_plan, plan)


if __name__ == "__main__":
    main()
