#!/usr/bin/env python3
"""Replay an early exact-fallback rule on a frozen generated Fisher mixture."""

import argparse
from hashlib import sha256
import importlib.util
import inspect
from itertools import permutations
import json
import os
from pathlib import Path
import platform
from statistics import mean, median
import sys
from time import perf_counter_ns, process_time_ns
import tracemalloc

import numpy as np


PLAN_SHA = "4d39b70046def92a5a215f1cc93bf13b3d5601355b6337fd57ce8a642edc4e47"
REJECTION = "first_ritz_ratio_exact_fallback"


def digest(data):
    return sha256(data).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"fingerprint mismatch for {path}")
    return raw


def write(path, value):
    encoded = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x") as out:
        out.write(encoded)


def authenticated_modules(args, plan):
    root = args.adaptive.resolve()
    path = root / "adaptive.py"
    checked(path, plan["adaptive_source_sha256"])
    spec = importlib.util.spec_from_file_location("archived_adaptive", path)
    adaptive = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(adaptive)
    parent_plan = json.loads(checked(root / "protocol.json", plan["adaptive_protocol_sha256"]))
    calibration = json.loads(checked(root / "run/calibration.json", plan["adaptive_calibration_sha256"]))
    receipt = json.loads(checked(root / "run/confirmation.json", plan["adaptive_confirmation_sha256"]))
    confirmation = json.loads(checked(root / "run/confirmation-manifest.json", plan["adaptive_confirmation_manifest_sha256"]))
    assert receipt["manifest_sha256"] == plan["adaptive_confirmation_manifest_sha256"]
    assert calibration["selected"] == confirmation["knobs"] == receipt["selected"] == plan["locked_adaptive_config"]
    prior, original_plan, original = adaptive.load_parent(args.parent.resolve(), parent_plan)
    checked(Path(prior.__file__), plan["ordinary_exact_factor_source_sha256"])
    development = json.loads(checked(Path(__file__).parent / "development-traces.json", plan["development_traces_sha256"]))
    assert development["prior_receipt_sha256"] == plan["adaptive_confirmation_sha256"]
    assert set(development["cells"]) == set(receipt["results"]) and len(development["cells"]) == 24
    assert development["threshold"] == .5
    for key, row in receipt["results"].items():
        trace = row["numerical"]["adaptive"]
        first = trace["trial_history"][0]
        ratio = 1 - first["rank_boundary_ritz_gap"] / first["min_returned_ritz"]
        cell = development["cells"][key]
        assert ratio == cell["first_ritz_fifth_over_fourth"]
        assert (ratio >= .5) == cell["early_reject_prediction"] == (trace["decision"] == "exact_fallback")
    return adaptive, parent_plan, prior, original_plan, original, confirmation


def build_early_reject_solver(adaptive):
    """Make one scoped insertion in the authenticated adaptive solve source."""
    original = inspect.getsource(adaptive.solve)
    anchor = "        u = projected @ small\n"
    assert original.count(anchor) == 1
    gate = '''        if step == 2 and ev[top-1] > 0.0 and 2 * ev[top] >= ev[top-1]:
            reason = "first_ritz_ratio_exact_fallback"
            history.append({"range_steps": step,
                            "initial_ritz_fifth_to_fourth": float(ev[top] / ev[top-1]),
                            "decision": reason})
            del projected, fq, ev, small
            break
'''
    source = original.replace(anchor, gate + anchor)
    namespace = dict(vars(adaptive))
    exec(compile(source, "<authenticated-solve-with-first-ritz-guard>", "exec"), namespace)
    return namespace["solve"], digest(source.encode())


def bitwise(left, right):
    return all(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
               for a, b in zip(left,right,strict=True))


def methods_for(width, seed, plan, adaptive, solver_plan, prior, early):
    rank = solver_plan["common_return_rank"]
    range_seed = [plan["range_rng_entropy_prefix"], width, seed]
    cert_seed = [plan["certificate_rng_entropy_prefix"], width, seed]
    config = plan["locked_adaptive_config"]

    def exact(jacs, probabilities):
        return prior.dense_factor_exact(jacs, probabilities, rank, None)

    def unchanged(jacs, probabilities):
        factor = prior.centered_factor(jacs, probabilities)
        return adaptive.solve(prior, factor, solver_plan, config, range_seed, cert_seed)

    def quick(jacs, probabilities):
        factor = prior.centered_factor(jacs, probabilities)
        return early(prior, factor, solver_plan, config, range_seed, cert_seed)

    return dict(zip(plan["arm_order"], (exact, unchanged, quick), strict=True))


def assess(plan, adaptive, solver_plan, prior, width, spectrum, seed, inputs, methods, old_metrics, old_overlap):
    jacs, p, _, _ = inputs
    operator = prior.dense_covariance_operator(jacs, p)
    rng = np.random.default_rng(np.random.SeedSequence([plan["operator_probe_entropy_prefix"], width, seed]))
    test_vectors = rng.standard_normal((width, 8))
    factor = prior.centered_factor(jacs, p)
    errors = {
        "gram_against_explicit_dense": prior.relative_error(factor.T @ factor, operator),
        "eight_products_against_explicit_dense": prior.relative_error(prior.apply_factor(factor, test_vectors), operator @ test_vectors),
        "pinned_ld08_audit_against_explicit_dense": prior.relative_error(old_metrics(jacs, p)["fisher"], operator),
    }
    threshold = solver_plan["accuracy"]["operator_rel_error_max"]
    assert max(errors.values()) <= threshold
    top = solver_plan["subspace_rank"]
    rank = solver_plan["common_return_rank"]
    covariance_reference = prior.leading(operator, rank)
    expected = methods["ordinary_exact_factor"](jacs, p)
    unchanged, before = methods["adaptive_unchanged"](jacs, p)
    candidate, after = methods["early_exact_fallback"](jacs, p)
    boundary = float(covariance_reference[0][top-1] - covariance_reference[0][top])
    identified = boundary > 2 * solver_plan["accuracy"]["perturbation_relative_budget"] * float(covariance_reference[0][0])
    assert identified == (spectrum in ("wide_gap", "mid_gap"))
    flags = {"bitwise_factor_fallback": None, "bitwise_unchanged_acceptance": None, "realized_complement_audit": None}
    same_oracle = bitwise(candidate, expected)
    same_adaptive = bitwise(candidate, unchanged)
    assert np.isfinite(candidate[0]).all() and np.isfinite(candidate[1]).all()
    false_reject = before["decision"] == "accepted" and after.get("fallback_reason") == REJECTION
    if after.get("fallback_reason") == REJECTION:
        assert len(after["trial_history"]) == 1 and after["operator_columns"] == 36
        assert after["trial_history"][0]["initial_ritz_fifth_to_fourth"] >= .5
    else:
        assert before == after and same_adaptive
    scores = prior.subspace_metrics(operator, candidate, covariance_reference[1], covariance_reference[0], top, old_overlap)
    cluster = plan["spectra"][spectrum]["comparison_cluster_rank"]
    if cluster > top:
        flags["full_cluster_checks"] = prior.subspace_metrics(operator, candidate, covariance_reference[1], covariance_reference[0], cluster, old_overlap)
    if after["decision"] == "accepted":
        basis = candidate[1][:, :top]
        complement = adaptive.orthogonal_complement(basis, adaptive.symmetric_right_complement(operator, basis))
        actual = float(np.linalg.eigvalsh(prior.symmetric(complement))[-1])
        record = after["trial_history"][-1]
        good = (actual <= record["complement_upper_bound"] + 1e-12 and
                scores["normalized_projector_distance"] <= record["conditional_projector_error_upper"] + 1e-12)
        flags["realized_complement_audit"] = {"actual_largest_eigenvalue": actual, "valid": good}
        flags["bitwise_unchanged_acceptance"] = same_adaptive
        passed = identified and good and same_adaptive and before["decision"] == "accepted" and adaptive.threshold_ok(solver_plan, scores)
    else:
        flags["bitwise_factor_fallback"] = same_oracle
        passed = same_oracle
    if spectrum == "wide_gap":
        passed = passed and before["decision"] == after["decision"] == "accepted"
    return {"numerical_pass": passed, "physical_rank_four_gap": boundary, "rank_four_identified": identified,
            "operator_relative_errors": errors, "subspace_checks": scores, "audit_flags": flags,
            "unchanged": before, "candidate": after, "false_early_fallback": false_reject}


def sample_block(cases, arm, order, *, timed):
    case_wall, case_cpu = {}, {}
    start_cpu = process_time_ns()
    start_wall = perf_counter_ns()
    for name in order:
        resident, methods = cases[name]
        if timed:
            cpu, wall = process_time_ns(), perf_counter_ns()
        result = methods[arm](*resident)
        if timed:
            case_wall[name] = (perf_counter_ns() - wall) / 1000
            case_cpu[name] = (process_time_ns() - cpu) / 1000
        del result
    return (perf_counter_ns() - start_wall) / 1000, (process_time_ns() - start_cpu) / 1000, case_wall, case_cpu


def timing_and_peaks(plan, width, cases):
    arms = plan["arm_order"]
    cases_at_width = list(cases)
    timing = plan["timing"]
    assert len(cases_at_width) == 8
    for arm in arms:
        for _ in range(timing["warmups_per_arm"]):
            sample_block(cases, arm, cases_at_width, timed=False)
    arm_orders = list(permutations(arms)) * 2
    assert len(arm_orders) == timing["repetitions"]
    rng = np.random.default_rng(np.random.SeedSequence([plan["timing_order_entropy_prefix"], width]))
    rotation = int(rng.integers(len(arm_orders)))
    arm_orders = arm_orders[rotation:] + arm_orders[:rotation]
    logs = {arm: {"wall_us": [], "process_cpu_us": [],
                  "case_wall_us": {key: [] for key in cases}, "case_cpu_us": {key: [] for key in cases},
                  "tracked_peak_bytes": []} for arm in arms}
    order_trace = []
    for schedule in arm_orders:
        order = rng.permutation(cases_at_width).tolist()
        order_trace.append({"arms": schedule, "cases": order})
        for arm in schedule:
            wall, cpu, w, c = sample_block(cases, arm, order, timed=True)
            log = logs[arm]
            log["wall_us"].append(wall)
            log["process_cpu_us"].append(cpu)
            for key in cases:
                log["case_wall_us"][key].append(w[key])
                log["case_cpu_us"][key].append(c[key])
    for arm in arms:
        for _ in range(plan["memory"]["trace_repetitions"]):
            tracemalloc.start()
            sample_block(cases, arm, cases_at_width, timed=False)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            logs[arm]["tracked_peak_bytes"].append(peak)
    return logs, order_trace


def paired(first, second, plan):
    timing = plan["timing"]
    differences = [a-b for a,b in zip(first,second,strict=True)]
    effect = median(differences)
    mad = median(abs(d-effect) for d in differences)
    fraction = effect / median(first)
    wins = sum(d > 0 for d in differences)
    return {"exact_median_us": median(first), "alternative_median_us": median(second), "paired_saving_us": effect,
            "paired_saving_fraction": fraction, "paired_saving_mad_us": mad, "positive_blocks": wins,
            "passes_latency_gate": (fraction >= timing["min_paired_wall_and_cpu_fraction"] and
                                    effect > timing["paired_mad_multiplier"] * mad and wins >= timing["minimum_positive_blocks"])}


def mixture_metrics(plan, logs, numeric):
    base, _, candidate = plan["arm_order"]
    effects = {arm: {clock: paired(logs[base][clock], logs[arm][clock], plan) for clock in ("wall_us", "process_cpu_us")}
               for arm in plan["arm_order"][1:]}
    peaks = {arm: median(block["tracked_peak_bytes"]) for arm,block in logs.items()}
    accepted = [key for key,row in numeric.items() if row["candidate"]["decision"] == "accepted"]
    accepted_set = set(accepted)
    declined = [key for key in numeric if key not in accepted_set]
    branch = {}
    for clock in ("case_wall_us", "case_cpu_us"):
        savings = {key: median([a-b for a,b in zip(logs[base][clock][key],logs[candidate][clock][key],strict=True)])
                   for key in numeric}
        benefit = mean(savings[key] for key in accepted) if accepted else None
        overhead = mean(-savings[key] for key in declined) if declined else None
        break_even = (overhead / (overhead + benefit) if benefit is not None and benefit > 0 and
                      overhead is not None and overhead >= 0 else None)
        branch[clock] = {"accepted_mean_paired_saving_us": benefit, "fallback_mean_paired_overhead_us": overhead,
                         "acceptance_fraction_for_break_even": break_even, "paired_case_savings_us": savings}
    gate = (all(pair["passes_latency_gate"] for pair in effects[candidate].values()) and
            peaks[candidate] <= plan["memory"]["maximum_all_case_peak_ratio_for_gate"] * peaks[base])
    return {"all_case_paired_effects": effects, "tracked_peak_medians_bytes": peaks,
            "candidate_mix_clock_branch_costs": branch, "candidate_mix_acceptance_fraction": len(accepted) / len(numeric),
            "local_width_practical_gate": gate}


def get_lock_sources(plan, prior, early_sha):
    return {"protocol": plan["protocol"], "protocol_sha256": PLAN_SHA,
            "runner_sha256": digest(Path(__file__).read_bytes()), "compiled_rule_sha256": early_sha,
            "ordinary_exact_source_sha256": digest(Path(prior.__file__).read_bytes()),
            "development_traces_sha256": plan["development_traces_sha256"],
            "numpy": np.__version__, "python": platform.python_version()}


def freeze(args, plan, prior, early_sha, old, previous):
    inputs = {prior.key_for(w,s,k): prior.input_hash(prior.fixture(plan,w,s,k)) for w,s,k in prior.cases(plan)}
    assert len(inputs) == 24 and not set(inputs.values()) & (set(old["input_hashes"].values()) | set(previous["fresh_input_hashes"].values()))
    meta = get_lock_sources(plan, prior, early_sha)
    meta["confirmation_inputs_sha256"] = inputs
    write(args.work / "manifest.json", meta)


def run(args, plan, adaptive, solver_plan, prior, old_plan, early, early_sha):
    locked_bytes = (args.work / "manifest.json").read_bytes()
    lock = json.loads(locked_bytes)
    fixed = get_lock_sources(plan, prior, early_sha)
    assert all(lock[key] == value for key,value in fixed.items())
    old_metrics, old_overlap = prior.fixed_audit(args.repo, old_plan)
    pools = prior.thread_attestation(plan["timing"]["blas_threads"])
    t0 = os.getloadavg()
    tracemalloc.start()
    trace_fixture = np.empty((64, 64), dtype=np.float64)
    sample_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert sample_peak >= trace_fixture.nbytes
    allocator = {"expected_array_bytes": trace_fixture.nbytes, "traced_peak_bytes": sample_peak}
    del trace_fixture
    results = {}
    for width in plan["widths"]:
        cases, numeric = {}, {}
        for specimen in (row for row in prior.cases(plan) if row[0] == width):
            _, regime, seed = specimen
            key = prior.key_for(*specimen)
            inputs = prior.fixture(plan, *specimen)
            assert prior.input_hash(inputs) == lock["confirmation_inputs_sha256"][key]
            methods = methods_for(width,seed,plan,adaptive,solver_plan,prior,early)
            numeric[key] = assess(plan,adaptive,solver_plan,prior,width,regime,seed,inputs,methods,old_metrics,old_overlap)
            cases[key] = inputs[:2], methods
        logs, order = timing_and_peaks(plan, width, cases)
        row = mixture_metrics(plan, logs, numeric)
        results[str(width)] = {"numeric": numeric, "raw": logs, "balanced_orders": order, **row}
        print(width, row["local_width_practical_gate"], flush=True)
    assert sum(len(cell["numeric"]) for cell in results.values()) == len(lock["confirmation_inputs_sha256"]) == 24
    all_numeric = all(row["numerical_pass"] for group in results.values() for row in group["numeric"].values())
    write(args.work / "summary.json", {"protocol": plan["protocol"], "manifest_sha256": digest(locked_bytes),
                                      "host": platform.platform(), "threadpools": pools, "load_before": t0,
                                      "load_after": os.getloadavg(), "allocator_calibration": allocator,
                                      "all_case_numerical_pass": all_numeric,
                                      "width_384_equal_mix_gate_pass": all_numeric and results["384"]["local_width_practical_gate"],
                                      "results": results})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run"))
    for option in ("parent", "adaptive", "repo", "work"):
        p.add_argument(f"--{option}", type=Path, required=True)
    args = p.parse_args()
    if not __debug__:
        p.error("the benchmark requires active assertions")
    plan = json.loads(checked(Path(__file__).parent / "protocol.json", PLAN_SHA))
    adaptive, solver_plan, prior, old_plan, old, previous = authenticated_modules(args, plan)
    prior.thread_attestation(plan["timing"]["blas_threads"])
    early, early_sha = build_early_reject_solver(adaptive)
    args.work.mkdir(parents=True, exist_ok=True)
    if args.action == "freeze":
        freeze(args, plan, prior, early_sha, old, previous)
    else:
        run(args, plan, adaptive, solver_plan, prior, old_plan, early, early_sha)


if __name__ == "__main__":
    main()
