#!/usr/bin/env python3
"""Replay a locked generated predictive-Fisher construction and solve study."""

import argparse
import ast
from hashlib import sha256
from itertools import permutations, product
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
from time import perf_counter_ns, process_time_ns
import tracemalloc

import numpy as np
from threadpoolctl import threadpool_info


PLAN_SHA = "477c86d5c080c984a4fb3c5af89e9d36fcc2c99f19f554029b54cd52081fbc39"


def digest(data):
    return sha256(data).hexdigest()


def write(path, value):
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x") as out:
        out.write(payload)


def fixed_audit(repo, plan):
    """Load the pinned NumPy metrics alone, without model-training imports."""
    key = f'{plan["prior_audit_revision"]}:{plan["prior_audit_path"]}'
    source = subprocess.check_output(["git", "-C", str(repo), "show", key])
    assert digest(source) == plan["prior_audit_sha256"]
    definitions = [item for item in ast.parse(source).body
                   if isinstance(item, ast.FunctionDef) and item.name in ("metrics", "overlap")]
    assert len(definitions) == 2
    namespace = {"np": np, "RANK": plan["subspace_rank"]}
    exec(compile(ast.Module(definitions, type_ignores=[]), plan["prior_audit_path"], "exec"), namespace)
    return namespace["metrics"], namespace["overlap"]


def fixture(plan, width, spectrum, seed):
    classes = plan["classes"]
    n = plan["samples_at_width"][str(width)]
    regime = plan["spectra"][spectrum]
    initial = np.array(regime["leading"], dtype=np.float64)
    tail = np.linspace(regime["rest_start"], regime["rest_end"], width - initial.size)
    values = np.concatenate([initial, tail])
    rng = np.random.default_rng(np.random.SeedSequence([seed, width, tuple(plan["spectra"]).index(spectrum)]))
    p = rng.uniform(0.3, 2.0, size=(n, classes))
    p /= p.sum(axis=1, keepdims=True)
    root_p = np.sqrt(p)
    # A Householder reflection maps the first identity column to root_p.
    vector = -root_p.copy()
    vector[:, 0] += 1.0
    normal = np.einsum("ni,ni->n", vector, vector)
    reflection = np.eye(classes)[None] - 2 * (vector[:, :, None] * vector[:, None, :]) / normal[:, None, None]
    nullspace = reflection[:, :, 1:]
    latent_frame = np.linalg.qr(rng.standard_normal((n * (classes - 1), width)), mode="reduced")[0]
    feature_frame = np.linalg.qr(rng.standard_normal((width, width)), mode="reduced")[0]
    latent_block = (latent_frame * np.sqrt(n * values)) @ feature_frame.T
    factor = nullspace @ latent_block.reshape(n, classes - 1, width)
    jacs = factor / root_p[:, :, None] + rng.standard_normal((n, 1, width))
    return jacs, p, values, feature_frame


def input_hash(fixture_values):
    h = sha256()
    for array in fixture_values:
        h.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    return h.hexdigest()


def centered_factor(jacs, p):
    center = np.einsum("nc,ncd->nd", p, jacs, optimize=True)
    factor = jacs.copy()
    factor -= center[:, None, :]
    factor *= np.sqrt(p / len(p))[:, :, None]
    return factor.reshape(-1, factor.shape[-1])


def dense_covariance_operator(jacs, p):
    classes = p.shape[1]
    width = jacs.shape[-1]
    covariance = -p[:, :, None] * p[:, None, :]
    index = np.arange(classes)
    covariance[:, index, index] += p
    weighted = covariance @ jacs
    return (jacs.reshape(-1, width).T @ weighted.reshape(-1, width)) / len(p)


def symmetric(matrix):
    return (matrix + matrix.T) * 0.5


def leading(operator, rank):
    values, vectors = np.linalg.eigh(symmetric(operator))
    return values[-rank:][::-1].copy(), vectors[:, -rank:][:, ::-1].copy()


def dense_covariance_exact(jacs, p, rank, _sketch_seed):
    return leading(dense_covariance_operator(jacs, p), rank)


def dense_factor_exact(jacs, p, rank, _sketch_seed):
    factor = centered_factor(jacs, p)
    return leading(factor.T @ factor, rank)


def apply_factor(factor, panel):
    return factor.T @ (factor @ panel)


def matrix_free_range(jacs, p, rank, sketch_seed, plan):
    factor = centered_factor(jacs, p)
    width = jacs.shape[-1]
    probe_width = plan["subspace_rank"] + plan["oversampling"]
    basis = np.random.default_rng(sketch_seed).standard_normal((width, probe_width))
    for _ in range(plan["orthonormalized_operator_steps"]):
        basis = np.linalg.qr(apply_factor(factor, basis), mode="reduced")[0]
    compressed = basis.T @ apply_factor(factor, basis)
    eig, vectors = leading(compressed, rank)
    return eig, basis @ vectors


def relative_error(result, truth):
    return float(np.linalg.norm(result - truth) / np.linalg.norm(truth))


def subspace_metrics(operator, candidate, truth, exact_values, rank, repo_overlap):
    ev, basis = candidate[0][:rank], candidate[1][:, :rank]
    v = truth[:, :rank]
    coordinates = v.T @ basis
    alignment = float(np.square(coordinates).sum() / rank)
    if rank == 4:
        assert abs(alignment - repo_overlap(v, basis)) < 1e-14
    af = operator @ basis
    return {
        "ld08_overlap": alignment,
        "normalized_projector_distance": float(np.linalg.norm(basis - v @ coordinates) / np.sqrt(rank)),
        "normalized_invariance_residual": float(np.linalg.norm(af - basis @ (basis.T @ af)) / np.linalg.norm(af)),
        "relative_ritz_eigenvalue_error": relative_error(ev, exact_values[:rank]),
        "orthogonality_residual": float(np.linalg.norm(basis.T @ basis - np.eye(rank))),
    }


def validate_case(plan, width, spectrum, seed, inputs, methods, old_metrics, old_overlap):
    jacs, p, eigen, true_u = inputs
    rng = np.random.default_rng(np.random.SeedSequence([plan["probe_rng_entropy_prefix"], width, seed]))
    probes = rng.standard_normal((width, 8))
    p_sum_error = float(np.max(np.abs(p.sum(axis=1) - 1)))
    assert np.all(p > 0) and p_sum_error < 1e-15
    true = (true_u * eigen) @ true_u.T
    covariance = dense_covariance_operator(jacs, p)
    factor = centered_factor(jacs, p)
    shift = rng.normal(size=(len(p), 1, width))
    gram = factor.T @ factor
    audit = old_metrics(jacs, p)["fisher"]
    products = apply_factor(factor, probes)
    errors = {
        "dense_covariance_vs_constructed": relative_error(covariance, true),
        "dense_factor_vs_constructed": relative_error(gram, true),
        "dense_factor_vs_covariance": relative_error(gram, covariance),
        "pinned_ld08_contraction_vs_constructed": relative_error(audit, true),
        "eight_matrix_free_products_vs_constructed": relative_error(products, true @ probes),
        "eight_matrix_free_products_vs_covariance": relative_error(products, covariance @ probes),
        "covariance_common_logit_gradient_shift": relative_error(dense_covariance_operator(jacs+shift, p), covariance),
        "factor_common_logit_gradient_shift": relative_error(centered_factor(jacs+shift, p), factor),
    }
    assert max(errors.values()) <= plan["accuracy"]["operator_rel_error_max"]
    exact_values, exact_vectors = methods["dense_covariance_exact"](jacs, p)
    top = plan["subspace_rank"]
    cluster = plan["spectra"][spectrum]["comparison_cluster_rank"]
    gap = float(exact_values[top-1] - exact_values[top])
    perturbation_budget = plan["accuracy"]["perturbation_relative_budget"]
    resolved = bool(gap > 2 * perturbation_budget * exact_values[0])
    assert resolved == (spectrum == "clear")
    checks = {}
    for name, method in methods.items():
        estimate = method(jacs, p)
        ranks = sorted({top, cluster})
        checks[name] = {str(rank): subspace_metrics(covariance, estimate, exact_vectors, exact_values, rank, old_overlap)
                        for rank in ranks}
    if resolved:
        selected = checks["matrix_free_range"][str(top)]
        fidelity = (selected["ld08_overlap"] >= plan["accuracy"]["overlap_min_clear"] and
                    selected["normalized_invariance_residual"] <= plan["accuracy"]["invariance_residual_max_clear"])
        witness = None
    else:
        alternate_index = list(range(width))
        alternate_index[2:6] = [4, 5, 2, 3]
        alt_u = true_u[:, alternate_index]
        perturbed = (alt_u * eigen) @ alt_u.T
        operator_delta = float(np.max(np.abs(np.linalg.eigvalsh(symmetric(perturbed - true)))) / eigen[0])
        witness = {"relative_operator_change": operator_delta,
                   "two_valid_top_four_projector_overlap": old_overlap(true_u[:, :top], alt_u[:, :top]),
                   "within_registered_perturbation": operator_delta <= perturbation_budget}
        assert witness["within_registered_perturbation"]
        assert abs(witness["two_valid_top_four_projector_overlap"] - 0.5) < 1e-14
        fidelity = None
    return {
        "absolute_p_min": float(p.min()), "absolute_p_max": float(p.max()), "probability_row_sum_error": p_sum_error,
        "reference_eigenvalues_first_six": exact_values.tolist(), "rank_four_gap": gap,
        "registered_gap_resolved": resolved, "alternate_projector_witness": witness, "operator_errors": errors,
        "subspace_checks": checks, "clear_numeric_fidelity": fidelity,
    }


def get_peaks(jacs, p, methods, samples):
    peaks = {}
    for name, method in methods.items():
        used = []
        for _ in range(samples):
            tracemalloc.start()
            returned = method(jacs, p)
            used.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
            del returned
        peaks[name] = {"samples": used, "median": median(used)}
    return peaks


def timers(jacs, p, methods, plan, order_shift):
    arms = plan["arms"]
    timing = plan["timing"]
    for name in arms:
        for _ in range(timing["untimed_warmups_per_arm"]):
            methods[name](jacs, p)
    permutations_repeated = list(permutations(arms)) * 2
    assert len(permutations_repeated) == timing["balanced_blocks"]
    schedule = [permutations_repeated[(i + order_shift) % len(permutations_repeated)] for i in range(len(permutations_repeated))]
    wall = {name: [] for name in arms}
    cpu = {name: [] for name in arms}
    for order in schedule:
        for name in order:
            begin_cpu = process_time_ns()
            begin = perf_counter_ns()
            returned = methods[name](jacs, p)
            elapsed = perf_counter_ns() - begin
            elapsed_cpu = process_time_ns() - begin_cpu
            wall[name].append(elapsed / 1000)
            cpu[name].append(elapsed_cpu / 1000)
            del returned
    return wall, cpu, schedule


def paired_saving(reference, candidate, timing):
    samples = [a-b for a,b in zip(reference, candidate, strict=True)]
    central = median(samples)
    mad = median(abs(value-central) for value in samples)
    positive = sum(value > 0 for value in samples)
    positive_enough = positive >= timing["positive_blocks_min"]
    fraction = central / median(reference)
    return {"median_saving_us": central, "paired_saving_mad_us": mad, "positive_blocks": positive,
            "fraction_of_exact_median": fraction,
            "clears_jitter": positive_enough and central > timing["paired_MAD_multiplier"] * mad,
            "clears_practical_fraction": fraction >= timing["paired_speed_min_clear_w256"]}


def thread_attestation(expected):
    libraries = threadpool_info()
    assert libraries and all(pool["num_threads"] == expected for pool in libraries)
    return [{k: pool[k] for k in ("user_api", "internal_api", "num_threads", "version")} for pool in libraries]


def cases(plan):
    return product(plan["widths"], plan["spectra"], plan["fixture_seeds"])


def key_for(width, spectrum, seed):
    return f"{width}-{spectrum}-{seed}"


def prepare(work, repo, plan):
    fixed_audit(repo, plan)
    assert sum(1 for _ in cases(plan)) == 27
    inputs = {key_for(w, s, seed): input_hash(fixture(plan, w, s, seed)) for w, s, seed in cases(plan)}
    write(work / "manifest.json", {"protocol": plan["protocol"], "plan_sha256": PLAN_SHA,
                                  "runner_sha256": digest(Path(__file__).read_bytes()), "input_hashes": inputs,
                                  "numpy": np.__version__, "python": platform.python_version()})


def execute(work, repo, plan):
    manifest = (work / "manifest.json").read_bytes()
    lock = json.loads(manifest)
    assert lock["plan_sha256"] == PLAN_SHA and lock["protocol"] == plan["protocol"]
    assert lock["runner_sha256"] == digest(Path(__file__).read_bytes())
    assert lock["numpy"] == np.__version__ and lock["python"] == platform.python_version()
    thread_records = thread_attestation(plan["timing"]["blas_threads"])
    load_before = os.getloadavg()
    old_metrics, old_overlap = fixed_audit(repo, plan)
    tracemalloc.start()
    allocation = np.empty((64, 64), dtype=np.float64)
    calibration = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert allocation.nbytes <= calibration
    calibration_receipt = {"array_expected_bytes": allocation.nbytes, "tracked_peak_bytes": calibration}
    del allocation
    results, decisions = {}, []
    for i, (width, spectrum, seed) in enumerate(cases(plan)):
        key = key_for(width, spectrum, seed)
        inputs = fixture(plan, width, spectrum, seed)
        assert input_hash(inputs) == lock["input_hashes"][key]
        sequence = np.random.SeedSequence([plan["range_rng_entropy_prefix"], width, seed])
        methods = {
            "dense_covariance_exact": lambda j,p: dense_covariance_exact(j,p,6,sequence),
            "dense_factor_exact": lambda j,p: dense_factor_exact(j,p,6,sequence),
            "matrix_free_range": lambda j,p: matrix_free_range(j,p,6,sequence,plan),
        }
        evidence = validate_case(plan, width, spectrum, seed, inputs, methods, old_metrics, old_overlap)
        wall, cpu, orders = timers(*inputs[:2], methods, plan, i)
        peaks = get_peaks(*inputs[:2], methods, plan["memory"]["untimed_trace_repetitions"])
        names = plan["arms"]
        candidate = names[-1]
        wall_delta, cpu_delta = [{exact: paired_saving(values[exact], values[candidate], plan["timing"])
                                  for exact in names[:-1]} for values in (wall, cpu)]
        passed = None
        if width == plan["widths"][-1] and spectrum == "clear":
            passed = (evidence["clear_numeric_fidelity"] and
                      all(pair["clears_jitter"] and pair["clears_practical_fraction"] for pair in wall_delta.values()) and
                      all(peaks[candidate]["median"] <= peaks[exact]["median"] for exact in names[:-1]))
            decisions.append(passed)
        results[key] = {"numerical": evidence, "wall_samples_us": wall, "process_cpu_samples_us": cpu,
                        "wall_median_us": {name: median(wall[name]) for name in names},
                        "cpu_median_us": {name: median(cpu[name]) for name in names},
                        "paired_block_order": orders, "tracked_peak_bytes": peaks,
                        "paired_wall_savings_vs_exact": wall_delta, "paired_cpu_savings_vs_exact": cpu_delta,
                        "clear_w256_practical_pass": passed}
    assert len(results) == len(lock["input_hashes"]) and len(decisions) == len(plan["fixture_seeds"])
    write(work / "summary.json", {"protocol": plan["protocol"], "manifest_sha256": digest(manifest),
                                 "host": platform.platform(), "threadpools": thread_records,
                                 "baseline_input_bytes_excluded_from_peaks": True,
                                 "shared_host_load_before": load_before, "shared_host_load_after": os.getloadavg(),
                                 "allocator_calibration": calibration_receipt, "clear_w256_practical_gate": all(decisions),
                                 "all_clear_numeric_fidelity": all(value["numerical"]["clear_numeric_fidelity"]
                                                                   for key, value in results.items() if "-clear-" in key),
                                 "results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("the experiment requires active assertions")
    plan_bytes = (Path(__file__).parent / "protocol.json").read_bytes()
    assert digest(plan_bytes) == PLAN_SHA
    plan = json.loads(plan_bytes)
    assert plan["subspace_rank"] == 4 and plan["oversampling"] == 8
    args.work.mkdir(parents=True, exist_ok=True)
    thread_attestation(plan["timing"]["blas_threads"])
    (prepare if args.action == "freeze" else execute)(args.work, args.repo, plan)


if __name__ == "__main__":
    main()
