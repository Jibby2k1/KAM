#!/usr/bin/env python3
"""Validate the locked Fisher solver on generated inputs to frozen K1 and T1."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch


PROTOCOL_SHA = "e24c80c83a528b89d9775a4a783b2b7a54bb9cf8ed4835c6c59d5b97e8957ec1"


def digest(data):
    return sha256(data).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"unexpected fingerprint at {path}")
    return raw


def write(path, value):
    encoded = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x") as output:
        output.write(encoded)


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dependencies(args, plan):
    repo = args.repo.resolve()
    fits = args.fits.resolve()
    receipt = json.loads(checked(fits / "manifest.json", plan["fit_manifest_sha256"]))
    attestation = json.loads(checked(repo / "results/general_benchmarks_evidence_loss/ld-mixed-fisher-manifest.json",
                                    plan["frozen_checkpoint_attestation_sha256"]))
    assert receipt["protocol"] == "kam-ld01-mixed-capability-acquisition-v1"
    assert receipt["width"] == plan["token_width"] and receipt["steps"] == plan["checkpoint_age"]
    assert attestation["parent_manifest_sha256"] == plan["fit_manifest_sha256"]
    for path, expected in receipt["sources"].items():
        checked(repo / path, expected)
    checked(repo / "scripts/audit_kam_mixed_fisher.py", plan["hook_source_sha256"])
    for path, expected in attestation["sources"].items():
        checked(repo / path, expected)

    seed, age = plan["checkpoint_seed"], plan["checkpoint_age"]
    weights, trace_hashes = {}, []
    for arm, expected in plan["arms"].items():
        tag = f"{arm}-{seed}"
        directory = fits / tag
        row = json.loads(checked(directory / "outcome.json", expected["fit_receipt_sha256"]))
        pin = attestation["fit"][tag]
        assert (row["arm"], row["seed"], row["steps"], row["params"]) == (arm, seed, age, expected["parameters"])
        assert row["manifest_sha256"] == plan["fit_manifest_sha256"]
        assert pin["receipt"] == expected["fit_receipt_sha256"]
        assert pin["models"][str(age)] == row["trace"][str(age)]["checkpoint_sha256"] == expected["weights_sha256"]
        weights[arm] = directory / f"{age}.pt"
        checked(weights[arm], expected["weights_sha256"])
        trace_hashes.append(row["train_sample_sha256"])
    assert trace_hashes[0] == trace_hashes[1]

    sys.path[:0] = [str(repo / "scripts"), str(repo)]
    import kam_mixed_capability_acquisition as model_source
    import audit_kam_mixed_fisher as hook
    assert Path(model_source.__file__).resolve().parent == Path(hook.__file__).resolve().parent == repo / "scripts"
    adaptive_root = args.adaptive.resolve()
    path = adaptive_root / "adaptive.py"
    checked(path, plan["adaptive_runner_sha256"])
    adaptive = import_file("locked_generated_adaptive_fisher", path)
    solver_plan = json.loads(checked(adaptive_root / "protocol.json", plan["adaptive_protocol_sha256"]))
    calibration = json.loads(checked(adaptive_root / "run/calibration.json", plan["adaptive_calibration_sha256"]))
    assert calibration["selected"] == plan["adaptive_selected"] and calibration["calibration_passed"]
    prior, _, _ = adaptive.load_parent(args.parent.resolve(), solver_plan)
    prior.thread_attestation(1)
    return weights, model_source, hook, adaptive, solver_plan, prior


def get_panels(plan, source):
    pairs = {}
    for stage in ("probe", "endpoint"):
        seeds = plan[f"{stage}_recipe"]
        data = source.generate(seeds["seed"], seeds["serial"], seeds["episodes_per_task"], plan["token_width"])
        pairs[stage] = {task: data[source.TASKS.index(task)] for task in plan["tasks"]}
    for task in plan["tasks"]:
        a, b = [pairs[stage][task][0] for stage in ("probe", "endpoint")]
        assert not {row.tobytes() for row in a} & {row.tobytes() for row in b}
    pins = {name: {task: source.bundle_hash(*data) for task, data in panel.items()} for name, panel in pairs.items()}
    assert len({value for panel in pins.values() for value in panel.values()}) == 4
    return pairs, pins


def log_probabilities(hook, net, trace_layer, inputs, step=None):
    values = torch.cat([hook.run_batch(net, trace_layer, batch, step) for batch in inputs.split(32)])
    return values.double().log_softmax(-1).numpy()


def heldout_response(plan, hook, net, inputs, labels, exact, approximate, seed):
    layer = plan["tap_layer"]
    baseline = log_probabilities(hook, net, layer, inputs)
    abs_pos = np.arange(len(labels))
    probability = np.exp(baseline)
    a, _, bt = np.linalg.svd(approximate.T @ exact)
    aligned = approximate @ a @ bt

    def signed_response(vectors):
        directions = plan["radius_l2"] * np.concatenate([vectors.T, -vectors.T])
        kl_trace, nll_trace = [], []
        for direction in directions:
            assert abs(np.linalg.norm(direction) - plan["radius_l2"]) < 1e-12
            shift = torch.as_tensor(direction, dtype=torch.float32)
            altered = log_probabilities(hook, net, layer, inputs, shift)
            kl_trace.append((probability * (baseline - altered)).sum(-1))
            nll_trace.append(baseline[abs_pos, labels] - altered[abs_pos, labels])
        return np.mean(kl_trace, axis=0), float(np.mean(nll_trace))

    exact_kl, exact_nll = signed_response(exact)
    candidate_kl, candidate_nll = signed_response(aligned)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    draws = rng.integers(0, len(labels), size=(plan["bootstrap_draws"], len(labels)))
    floor = plan["heldout_mean_kl_denominator_floor_nats"]
    ratios = (candidate_kl-exact_kl)[draws].mean(1) / np.maximum(exact_kl[draws].mean(1), floor)
    bounds = np.quantile(ratios, [0.025, 0.975]).tolist()
    margin = plan["heldout_relative_mean_kl_equivalence_margin"]
    return {"heldout_episodes": len(labels), "unperturbed_accuracy": float(np.mean(baseline.argmax(-1) == labels)),
            "exact_mean_predictive_kl_nats": float(exact_kl.mean()), "adaptive_mean_predictive_kl_nats": float(candidate_kl.mean()),
            "paired_relative_kl_delta": float((candidate_kl-exact_kl).mean() / max(exact_kl.mean(), floor)),
            "paired_relative_kl95": bounds, "kl_equivalence": bool(bounds[0] >= -margin and bounds[1] <= margin),
            "exact_gold_nll_delta_nats": exact_nll, "adaptive_gold_nll_delta_nats": candidate_nll}


def audit_cell(plan, model_source, hook, adaptive, solver_plan, prior, net, task, pair, endpoint):
    task_id = model_source.TASKS.index(task)
    rank = plan["rank"]
    logits, _, jac = hook.jacobians(net, plan["tap_layer"], torch.as_tensor(pair[0], dtype=torch.long))
    assert jac.shape == (plan["probe_recipe"]["episodes_per_task"], model_source.OPTIONS, plan["hidden_width"])
    probs = hook.stable_softmax(logits)
    exact = prior.dense_covariance_operator(jac, probs)
    audit = hook.metrics(jac, probs)["fisher"]
    factor = prior.centered_factor(jac, probs)
    rng = np.random.default_rng(np.random.SeedSequence([plan["range_entropy_prefix"], task_id, 1]))
    projections = rng.standard_normal((plan["hidden_width"], 8))
    errors = {"centered_gram": prior.relative_error(factor.T @ factor, exact),
              "pinned_audit": prior.relative_error(audit, exact),
              "eight_matrix_free_products": prior.relative_error(prior.apply_factor(factor, projections), exact @ projections)}
    assert max(errors.values()) <= plan["operator_relative_error_limit"]
    reference = prior.leading(exact, solver_plan["common_return_rank"])
    estimate, route = adaptive.solve(prior, factor, solver_plan, plan["adaptive_selected"],
                                     [plan["range_entropy_prefix"], task_id], [plan["certificate_entropy_prefix"], task_id])
    gap = float(reference[0][rank-1] - reference[0][rank])
    registered_resolved = gap > 2 * solver_plan["accuracy"]["perturbation_relative_budget"] * float(reference[0][0])

    def repo_overlap(left, right):
        return float(np.square(left.T @ right).sum() / rank)

    stats = prior.subspace_metrics(exact, estimate, reference[1], reference[0], rank, repo_overlap)
    comparison = heldout_response(plan, hook, net, torch.as_tensor(endpoint[0], dtype=torch.long), endpoint[1],
                                  reference[1][:, :rank], estimate[1][:, :rank],
                                  [plan["bootstrap_entropy_prefix"], task_id]) if registered_resolved else None
    cert = None
    passed = None
    if route["decision"] == "accepted":
        basis = estimate[1][:, :rank]
        projected = adaptive.orthogonal_complement(basis, adaptive.symmetric_right_complement(exact, basis))
        complement_lambda_max = float(np.linalg.eigvalsh(prior.symmetric(projected))[-1])
        certificate = route["trial_history"][-1]
        cert_passed = (complement_lambda_max <= certificate["complement_upper_bound"] + 1e-12 and
                       stats["normalized_projector_distance"] <= certificate["conditional_projector_error_upper"] + 1e-12)
        cert = {"exact_complement_lambda_max": complement_lambda_max, "realized_certificate_valid": bool(cert_passed)}
        passed = (registered_resolved and bool(cert_passed) and adaptive.threshold_ok(solver_plan, stats) and
                  bool(comparison["kl_equivalence"]))
    return {"absolute_probability_min": float(probs.min()), "absolute_probability_max": float(probs.max()),
            "first_six_reference_eigenvalues": reference[0].tolist(), "rank_four_gap": gap,
            "rank_four_identified_at_registered_scale": registered_resolved, "operator_relative_errors": errors,
            "top_four_subspace": stats, "adaptive": route, "certificate": cert, "paired_heldout_response": comparison,
            "accepted_case_pass": passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    for option in ("repo", "fits", "parent", "adaptive", "work"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("the validation requires active assertions")
    plan = json.loads(checked(Path(__file__).parent / "protocol.json", PROTOCOL_SHA))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    weights, source, hook, adaptive, solver_plan, prior = dependencies(args, plan)
    sets, fingerprints = get_panels(plan, source)
    args.work.mkdir(parents=True, exist_ok=True)
    lock_path = args.work / "manifest.json"
    lock = {"protocol": plan["protocol"], "protocol_sha256": PROTOCOL_SHA,
            "runner_sha256": digest(Path(__file__).read_bytes()), "generated_inputs_sha256": fingerprints,
            "weights_sha256": {a: v["weights_sha256"] for a,v in plan["arms"].items()},
            "torch": str(torch.__version__), "numpy": np.__version__}
    if args.action == "freeze":
        write(lock_path, lock)
        return
    manifest = lock_path.read_bytes()
    assert json.loads(manifest) == lock
    cells = {}
    for arm, path in weights.items():
        model = source.model(plan["checkpoint_seed"], arm, "cpu").eval().requires_grad_(False)
        assert sum(p.numel() for p in model.parameters()) == plan["arms"][arm]["parameters"]
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"], strict=True)
        cells[arm] = {task: audit_cell(plan, source, hook, adaptive, solver_plan, prior, model, task,
                                      sets["probe"][task], sets["endpoint"][task]) for task in plan["tasks"]}
    accepted = [(arm, task) for arm, rows in cells.items() for task, row in rows.items() if row["accepted_case_pass"] is not None]
    gate = ({arm for arm, _ in accepted} == set(plan["arms"]) and {task for _, task in accepted} == set(plan["tasks"]) and
            all(cells[arm][task]["accepted_case_pass"] for arm, task in accepted))
    write(args.work / "summary.json", {"protocol": plan["protocol"], "manifest_sha256": digest(manifest),
                                      "accepted_cases": accepted, "nonvacuous_solver_transfer_gate": gate, "cases": cells})


if __name__ == "__main__":
    main()
