#!/usr/bin/env python3
"""Generated four-repeat anchor stress with fixed known-sign controls."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform

import numpy as np


HERE = Path(__file__).resolve().parent
TOL = 1e-11
SLICES = ("all", "affected", "unaffected")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_bytes())


def dump_new(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write("\n")


def pin_sources(repo, plan):
    loaded = []
    for name in ("repeated", "angular"):
        source = repo / plan["target_source"][name + "_source_path"]
        assert digest(source) == plan["target_source"][name + "_source_sha256"]
        spec = importlib.util.spec_from_file_location(f"kam_prior_{name}_source", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        loaded.append(module)
    return loaded


def load_locked(repo):
    plan_file, lock_file = HERE / "protocol.json", HERE / "lock.json"
    plan, lock = load_json(plan_file), load_json(lock_file)
    assert lock == {"protocol_sha256": digest(plan_file), "runner_sha256": digest(Path(__file__))}
    return plan, lock_file, pin_sources(repo, plan)


def sensor_inputs(config, orientation, affected, common_noise, order, fault_count, honest_radius):
    signs = np.asarray(config["query_relative_reference_signs"], dtype=float)
    amplitude = np.asarray(config["signal_amplitudes"], dtype=float)
    gain = np.asarray(config["noise_gains"], dtype=float)
    axes = np.eye(config["count"], dtype=float)
    ideal = orientation[:, None] * (signs * amplitude)[None, :]
    bad = np.zeros_like(ideal, dtype=bool)
    np.put_along_axis(bad, order[:, :fault_count], True, axis=1)
    bad &= affected[:, None]
    gain_signed = signs * gain
    additive_error = common_noise[:, None] * gain_signed[None, :]
    assert np.allclose(additive_error / gain_signed, common_noise[:, None], atol=1e-12, rtol=0)
    flipped = np.where(bad, -ideal, ideal)
    # Encode four independent reference axes and consume their observed products.
    observed_vectors = (flipped + additive_error)[:, :, None] * axes[None, :, :]
    radius = np.broadcast_to(gain * config["common_noise_absolute_bound"], ideal.shape).copy()
    if honest_radius:
        radius += bad * (2 * amplitude)
    return observed_vectors, axes, signs, radius, ideal, bad


def observe_controls(observed_vectors, axes):
    return np.einsum("fjd,jd->fj", observed_vectors, axes)


def decode_controls(observations, signs, radius):
    assert observations.shape[1] == 4
    votes = np.sign(observations) * signs[None, :]
    eligible = np.abs(observations) > radius + TOL
    plain_positive = np.sum(votes > 0, axis=1)
    plain_negative = np.sum(votes < 0, axis=1)
    plain = (plain_positive >= 3).astype(float) - (plain_negative >= 3).astype(float)
    positive = np.sum((votes > 0) & eligible, axis=1)
    negative = np.sum((votes < 0) & eligible, axis=1)
    strict = (positive >= 3).astype(float) - (negative >= 3).astype(float)
    return plain, strict, eligible, votes


def readout_target(primary, proxy, scale, ref, weights):
    radius = scale * proxy
    q, a, d, b = primary.transpose(1, 0, 2)
    query, _, allowed_q, *_ = ref.certificates(q, a, radius * weights[0], radius * weights[1])
    key, _, allowed_key, *_ = ref.certificates(d, b, radius * weights[2], radius * weights[3])
    return query * key, allowed_q & allowed_key, radius


def decision(target_margin, target_eligible, family_orientation, views):
    orientation = np.repeat(family_orientation, views)
    return target_margin * orientation, target_eligible & (orientation != 0)


def control_fixture(config):
    seen = np.array([[1., 1., 1., 1.], [1., 1., 1., -1.], [1., 1., -1., -1.],
                     [1., -1., -1., -1.], [.3, 1., 1., -1.]])
    radius = np.broadcast_to([.3, .3, .3, .3], seen.shape)
    plain, strict, certified, _ = decode_controls(seen, np.ones(4), radius)
    assert np.array_equal(plain, [1., 1., 0., -1., 1.])
    assert np.array_equal(strict, [1., 1., 0., -1., 0.])
    assert not certified[-1, 0]
    different = np.array([False, True])
    order = np.tile(np.arange(4), (2, 1))
    sensor = sensor_inputs(config, np.ones(2), different, np.array([-.17, .18]), order, 1, True)
    y, axes, signs, radius, _, _ = sensor
    ctrl_input = observe_controls(y, axes)
    pre = decode_controls(ctrl_input, signs, radius)
    # Target outcomes can be permuted after predictions. The sensor and decision
    # APIs have no outcome arguments.
    target_eligible = np.ones(2, dtype=bool)
    margin = np.array([1., 1.])
    out, accept = decision(margin, target_eligible, pre[1], 1)
    assert np.sum(accept & (out * np.ones(2) > TOL)) == 2
    assert np.sum(accept & (out * -np.ones(2) > TOL)) == 0
    for left, right in zip(pre, decode_controls(ctrl_input, signs, radius)):
        assert np.array_equal(left, right)


def calibrate(plan, replicated, ref, calibration_path):
    families, views = plan["families_calibration_per_seed"], plan["views_per_family"]
    rank = ((families + 1) * (100 - plan["target_alpha_percent"]) + 99) // 100
    assert (rank, families) == (184, 192)
    seal = []
    for seed in plan["seeds"]:
        base, errors, _, _ = replicated.generate(seed, plan["split_generator_blocks"]["nominal_calibration"],
            families, views, plan["dimensions_target"], plan["target_repeats_per_view"], ref)
        _, need, proxy = replicated.panel(base, errors, None, "four_observations")
        family_max = (need / proxy).reshape(families, views).max(axis=1)
        seal.append({"seed": seed, "rank": rank, "nominal_calibration_families": families,
                     "target_radius_multiplier": float(np.sort(family_max)[rank - 1])})
    dump_new(calibration_path, seal)


def score_slice(families, views, accepted, correct, decoded, orientation, target_eligible, valid_target,
                valid_control_majority):
    rows = np.repeat(families, views)
    wrong = accepted & ~correct
    joint = valid_target & np.repeat(valid_control_majority, views)
    return {
        "families": int(families.sum()), "views": int(rows.sum()),
        "orient_decoded_correct": int(np.sum(families & (decoded == orientation))),
        "orient_decoded_wrong": int(np.sum(families & (decoded == -orientation))),
        "orient_abstained": int(np.sum(families & (decoded == 0))),
        "eligible_target_views": int(np.sum(rows & target_eligible)),
        "accepted": int(np.sum(rows & accepted)), "wrong_accepted": int(np.sum(rows & wrong)),
        "valid_oriented_target_views": int(np.sum(rows & valid_target)),
        "jointly_valid_control_target_accepted": int(np.sum(rows & accepted & joint)),
        "jointly_valid_control_target_wrong_accepted": int(np.sum(rows & wrong & joint)),
    }


def run_one(plan, calibration, replicated, ref):
    seed = calibration["seed"]
    families, views = plan["families_holdout_per_seed"], plan["views_per_family"]
    config = plan["controls"]
    weights = replicated.ROLE_WEIGHTS
    base, errors, truth, inherited_flip = replicated.generate(seed, plan["split_generator_blocks"]["heldout"],
        families, views, plan["dimensions_target"], plan["target_repeats_per_view"], ref)
    original_mask = inherited_flip[::views]
    assert np.array_equal(inherited_flip, np.repeat(original_mask, views))
    assert int(original_mask.sum()) > 50
    rng = np.random.default_rng(np.random.SeedSequence([seed, config["control_rng_tag"]]))
    common_noise = rng.uniform(-config["common_noise_absolute_bound"], config["common_noise_absolute_bound"], families)
    order = np.argsort(rng.random((families, config["count"])), axis=1)
    scale = calibration["target_radius_multiplier"]
    rows, diagnostics = [], []
    for mode in plan["modes"]:
        affected = original_mask if mode["target_shared_flip"] else np.zeros(families, dtype=bool)
        orientation = np.where(affected, -1.0, 1.0)
        flipped = np.repeat(affected, views)
        primary, _, proxy = replicated.panel(base, errors, flipped, "four_observations")
        target, target_eligible, radius = readout_target(primary, proxy, scale, ref, weights)
        vectors, axes, signs, radii, ideal, bad = sensor_inputs(config, orientation, affected, common_noise, order,
            mode["faults_in_affected_families"], mode["honest_radius"])
        measured = observe_controls(vectors, axes)
        plain, strict, eligible, control_votes = decode_controls(measured, signs, radii)
        # Numerical and oracle checks occur after sensor and target policy calls.
        orientation_rows = np.repeat(orientation, views)
        corrected = primary.copy()
        corrected[:, 1, :] *= orientation_rows[:, None]
        corrected_margin, corrected_eligible, _ = readout_target(corrected, proxy, scale, ref, weights)
        assert np.array_equal(corrected_eligible, target_eligible)
        assert np.allclose(corrected_margin, target * orientation_rows, atol=TOL, rtol=0)
        true_oriented_need = np.max(np.linalg.norm(corrected - base, axis=-1) / weights, axis=1)
        valid_target = true_oriented_need <= radius + TOL
        valid_control = np.abs(measured - ideal) <= radii + TOL
        assert np.all(~(valid_control & eligible) | (control_votes == orientation[:, None]))
        if mode["honest_radius"]:
            assert np.all(valid_control)
        valid_control_majority = np.sum(valid_control & eligible, axis=1) >= 3
        assert np.all(strict[valid_control_majority] == orientation[valid_control_majority])
        assert np.all(np.sum(bad, axis=1) == np.where(affected, mode["faults_in_affected_families"], 0))
        diagnostics.append({
            "seed": seed, "mode": mode["name"], "affected_families": int(affected.sum()),
            "honest_radius_expectation": mode["honest_radius"],
            "any_control_bound_miss_families": int(np.any(~valid_control, axis=1).sum()),
            "affected_any_control_bound_miss_families": int(np.sum(affected & np.any(~valid_control, axis=1))),
            "affected_valid_control_majority_families": int(np.sum(affected & valid_control_majority)),
            "wrong_certified_control_votes_with_truthful_bounds": int(np.sum(eligible & valid_control &
                  (control_votes != orientation[:, None]))),
        })
        scopes = dict(all=np.ones(families, dtype=bool), affected=affected, unaffected=~affected)
        decisions = dict(zip(plan["methods"], (np.ones(families), plain, strict)))
        for name, decoded in decisions.items():
            margin, accepted = decision(target, target_eligible, decoded, views)
            assert np.array_equal(accepted[~flipped], target_eligible[~flipped])
            assert np.array_equal(margin[~flipped], target[~flipped])
            correct = (margin * truth) > TOL
            for scope in SLICES:
                # Only the strict method exposes this proof-premise audit.
                joint = valid_control_majority if name == "strict_certified_majority" else np.zeros(families, dtype=bool)
                rows.append(dict(seed=seed, mode=mode["name"], method=name, subset=scope,
                    **score_slice(scopes[scope], views, accepted, correct, decoded, orientation,
                        target_eligible, valid_target, joint)))
    return rows, diagnostics


def aggregate(records, plan):
    keys = ("seed", "mode", "method", "subset")
    counts = {}
    for mode in plan["modes"]:
        name = mode["name"]
        counts[name] = {}
        for arm in plan["methods"]:
            counts[name][arm] = {}
            for subset in SLICES:
                found = [row for row in records if (row["mode"], row["method"], row["subset"]) == (name, arm, subset)]
                counts[name][arm][subset] = {k: sum(r[k] for r in found) for k in found[0] if k not in keys}
    return counts


def evaluate_gates(plan, aggregate, diagnostic):
    base, plain, certified = plan["methods"]
    modes = [r["name"] for r in plan["modes"]]
    min_accepted = plan["registered_tests"]["minimum_eligible_affected_fraction"]
    min_wrong = plan["registered_tests"]["minimum_wrong_share_for_corrupted_accepted"]
    gates = {}
    for mode in modes[1:3]:
        target, blind, check = (aggregate[mode][arm]["affected"] for arm in (base, plain, certified))
        gates[mode] = (
            target["accepted"] >= min_accepted * target["views"]
            and target["wrong_accepted"] >= min_wrong * target["accepted"]
            and all(a["accepted"] == target["accepted"] and a["wrong_accepted"] == 0
                    and a["orient_decoded_correct"] == a["families"] for a in (blind, check))
        )
    two = [aggregate[modes[3]][arm]["affected"] for arm in (plain, certified)]
    gates["two_flagged_abstention"] = all(a["accepted"] == 0 and a["orient_abstained"] == a["families"] for a in two)
    target, blind, check = (aggregate[modes[4]][arm]["affected"] for arm in (base, plain, certified))
    gates["three_flagged_certified_abstention"] = (
        check["accepted"] == 0 and check["orient_abstained"] == check["families"]
        and blind["accepted"] == target["accepted"]
        and blind["wrong_accepted"] >= min_wrong * blind["accepted"]
    )
    target, blind, check = (aggregate[modes[-1]][arm]["affected"] for arm in (base, plain, certified))
    silent = [row for row in diagnostic if row["mode"] == modes[-1]]
    gates["silent_reference_failure"] = (
        all(a["accepted"] == target["accepted"] and a["wrong_accepted"] >= min_wrong * a["accepted"] for a in (blind, check))
        and all(r["affected_any_control_bound_miss_families"] == r["affected_families"]
                and r["affected_valid_control_majority_families"] == 0 for r in silent)
    )
    gates["unaffected_parity"] = all(
        all(aggregate[mode][arm]["unaffected"][k] == aggregate[mode][base]["unaffected"][k]
            for k in ("accepted", "wrong_accepted", "eligible_target_views", "orient_decoded_correct"))
        for mode in modes for arm in (plain, certified)
    )
    gates["jointly_valid_no_wrong_acceptances"] = (
        all(aggregate[m][certified]["all"]["jointly_valid_control_target_wrong_accepted"] == 0 for m in modes)
        and all(aggregate[m][certified]["all"]["jointly_valid_control_target_accepted"] > 0 for m in modes)
        and all(r["any_control_bound_miss_families"] == 0 for r in diagnostic if r["honest_radius_expectation"])
    )
    return gates


def main(args):
    plan, lock, (replicated, ref) = load_locked(args.repo)
    control_fixture(plan["controls"])
    if args.self_test:
        print("Generated control voting, margin and no-outcome-interface fixtures passed.")
        return
    if args.output is None or args.seal is None:
        raise SystemExit("Specify both a fresh result and calibration seal.")
    if args.output.exists() or args.seal.exists():
        raise SystemExit("An existing result or calibration seal occupies this path.")
    calibrate(plan, replicated, ref, args.seal)
    sealed = load_json(args.seal)
    records, diagnostics = [], []
    for calibration in sealed:
        observed, checks = run_one(plan, calibration, replicated, ref)
        records.extend(observed)
        diagnostics.extend(checks)
    counts = aggregate(records, plan)
    gates = evaluate_gates(plan, counts, diagnostics)
    resource_counts = {
        "target_observations_per_view_all_methods": 4,
        "vector_roles_per_target_observation": 4,
        "controls_per_family_four_repeats": 0,
        "controls_per_family_control_methods": 4,
        "control_products_amortized_per_target_view": .5,
        "added_target_observations_for_control_methods": 0,
        "one_normalized_noise_draw_per_family_for_all_controls": 1,
        "target_truth_inputs_to_control_or_target_policy": 0,
    }
    report = {
        "study": plan["study"], "plan_sha256": digest(HERE / "protocol.json"), "lock_sha256": digest(lock),
        "calibration_seal_sha256": digest(args.seal),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "input_costs": resource_counts, "records": records, "diagnostics": diagnostics, "counts": counts,
        "gates": gates, "all_registered_result_gates": all(gates.values()),
    }
    dump_new(args.output, report)
    print(json.dumps({"gates": gates, "all_registered_result_gates": all(gates.values())}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[2])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seal", type=Path)
    main(parser.parse_args())
