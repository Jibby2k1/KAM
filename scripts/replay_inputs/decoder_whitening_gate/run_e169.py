"""E169 with a preregistered source gate before any held generation."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
E163 = ROOT.parent / "decoder_prequential_e163"
sys.path.insert(0, str(E163))
import experiment as old
import run as prior

PLAN = json.loads((ROOT / "design.json").read_bytes())
TOL = PLAN["feature_and_covariance_tolerance"]
SEEDS = old.SETUP["seed_pairs"]
BRANCHES = ("route", "dense")
EARLY = "early_post_switch_expected_nll"
RETAINED = "late_retained_expected_nll"
FILES = ("PROTOCOL.md", "design.json", "run_e169.py")


def require(flag, reason):
    if not flag:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def emit(name, value):
    path = ROOT / "receipts" / name
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")
    return path


def source_commitments():
    plan = load(ROOT / "receipts" / "design-lock.json")
    committed = {name: digest(ROOT / name) for name in FILES}
    require(plan["code_sha256"] == committed, "E169 frozen source files changed")
    for name, expected in PLAN["preserved_inputs_sha256"].items():
        require(digest(ROOT.parent / name) == expected, "original E163 or E166 commitment changed")
    return {"own": committed, "previous": PLAN["preserved_inputs_sha256"], "decoder": prior.architecture_pins(),
            "checkpoint_files": prior.assert_checkpoints()}


def tensor_fingerprint(model):
    h = sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode() + b"\0")
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def encode_models(panel):
    projection = old.fixed_projection()
    items = {}
    for seed in SEEDS:
        decoder = old.load_decoder(seed, "K1", digest)
        stable = tensor_fingerprint(decoder)
        features, _ = old.encode(decoder, panel.states, projection)
        require(stable == tensor_fingerprint(decoder), "frozen feature computation changed model tensors")
        items[str(seed)] = (features, stable)
    return items


def normalize_map(feature):
    rows = feature.reshape(-1, 32)
    S = rows.T @ rows / len(rows)
    eigen, U = np.linalg.eigh(S)
    positive_mass = float(eigen.sum())
    require(eigen[-1] > 0 and positive_mass > 0, "no positive second-moment mass")
    cutoff = float(eigen[-1] * PLAN["eigenvalue_relative_cutoff"])
    floor = PLAN["ridge_trace_fraction"] * positive_mass / 32
    require(eigen[0] >= -1e-12 * eigen[-1] and floor > 0, "invalid second-moment eigenvalues")
    rank = int(np.sum(eigen > cutoff))
    regularized = np.maximum(eigen, 0) + floor
    gain = 1 / np.sqrt(regularized)
    scale = 1 / np.sqrt(np.sum(np.maximum(eigen, 0) * gain ** 2))
    A = ((scale * gain)[None, :] * U) @ U.T
    condition = float(np.linalg.cond(A))
    occupancy = int(np.sum(eigen <= floor))
    expected_trace = float(np.trace(A.T @ S @ A))
    require(abs(expected_trace - 1.0) <= TOL and np.allclose(A, A.T, atol=TOL, rtol=0.0),
            "normalized second moment or symmetry fixture differs")
    gate = {
        "raw_second_moment_rank_32": rank == 32,
        "ridge_floor_count_admitted": occupancy <= PLAN["max_eigenvalues_at_or_below_floor"],
        "map_condition_admitted": condition <= PLAN["max_map_condition_number"],
    }
    result = {"raw_rank": rank, "eigenvalues_at_or_below_ridge_mass": occupancy,
              "minimum_eigenvalue": float(eigen[0]), "maximum_eigenvalue": float(eigen[-1]),
              "raw_second_moment_eigenvalues": eigen.tolist(),
              "floor": float(floor), "relative_cutoff": cutoff, "raw_trace": positive_mass,
              "transformed_trace": expected_trace, "map_condition": condition, "gate": gate}
    return A, result


def covariant_path(base, native, A, labels):
    """Match the same native optimizer under an exact change of coordinates."""
    baked = native @ A
    inv = np.linalg.inv(A)
    precondition = inv @ inv.T
    n, size, features = native.shape
    require(features == 32 and base.shape == (n, size, 8), "unexpected normalized head shape")
    B = np.zeros((n, 8, features))
    C = np.zeros_like(B)
    require(B.size // n == C.size // n == 256, "per-episode parameter count differs")
    old_native, preconditioned = np.empty(base.shape), np.empty(base.shape)
    covariance_error = 0.0
    for t in range(size):
        z, x = native[:, t], baked[:, t]
        pn = old.softmax(base[:, t] + np.einsum("ncd,nd->nc", B, z))
        px = old.softmax(base[:, t] + np.einsum("ncd,nd->nc", C, x))
        old_native[:, t] = pn
        preconditioned[:, t] = px
        target = old.EYE[labels[:, t]]
        B *= PLAN["decay"]
        C *= PLAN["decay"]
        B += PLAN["step"] * (target - pn)[..., None] * z[:, None, :]
        C += PLAN["step"] * (target - px)[..., None] * (x @ precondition)[:, None, :]
        covariance_error = max(covariance_error, float(np.max(np.abs(C - B @ inv.T))))
    score_error = float(np.max(np.abs(old_native - preconditioned)))
    baseline = old.online(base, native, labels, PLAN["step"], PLAN["decay"])
    native_replay_error = float(np.max(np.abs(old_native - baseline)))
    inverse_error = float(np.max(np.abs(baked @ inv - native)))
    require(max(covariance_error, score_error, native_replay_error, inverse_error) <= TOL,
            "covariant metric/feature replay exceeded float64 tolerance")
    require(np.array_equal(np.zeros((1, 32)) @ A, np.zeros((1, 32))), "whitening moved the feature origin")
    return {"covariant_update_max_abs": covariance_error,
            "covariant_probability_max_abs": score_error, "native_update_replay_max_abs": native_replay_error,
            "coordinate_inverse_max_abs": inverse_error}


def generated_fixture():
    rng = np.random.default_rng(PLAN["fixture_seed"])
    z = rng.normal(size=(4, 19, 32))
    stock = rng.normal(size=(4, 19, 8))
    labels = rng.integers(8, size=(4, 19))
    A, info = normalize_map(rng.normal(size=(20, 9, 32)) @ np.diag(np.linspace(0.2, 1.0, 32)))
    require(all(info["gate"].values()), "full-rank whitening synthetic fixture failed")
    exact = covariant_path(stock, z, A, labels)

    # A translation changes the bias-free class at the origin, and an explicit
    # offset correction recovers the corresponding synthetic affine logits.
    trial = rng.normal(size=(8, 32))
    translate = rng.normal(size=32)
    new_head = trial @ np.linalg.inv(A).T
    correction = -(translate @ new_head.T)
    moved = z @ A + translate
    translated_error = float(np.max(np.abs(moved @ new_head.T + correction - z @ trial.T)))
    require(np.max(np.abs(translate @ new_head.T)) > 0.01 and translated_error <= TOL,
            "translation fixture did not distinguish the 256-scalar linear class")
    Q, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    p = old.online(stock, z, labels, PLAN["step"], PLAN["decay"])
    q = old.online(stock, z @ Q, labels, PLAN["step"], PLAN["decay"])
    rotation = float(np.max(np.abs(p - q)))
    require(rotation <= TOL, "orthogonal rotation changed the isotropic trajectory")
    edited = labels.copy()
    edited[:, 8:] = (edited[:, 8:] + 1) % 8
    r = old.online(stock, z @ A, labels, PLAN["step"], PLAN["decay"])
    s = old.online(stock, z @ A, edited, PLAN["step"], PLAN["decay"])
    require(np.array_equal(r[:, :9], s[:, :9]) and not np.array_equal(r[:, 9], s[:, 9]),
            "label/update order fixture failed")
    return {**exact, "orthogonal_isotropic_probability_max_abs": rotation,
            "synthetic_affine_compensation_max_abs": translated_error, "predict_before_reveal_exact": True}


def frozen_causality_fixture():
    rng = np.random.default_rng(PLAN["fixture_seed"] + 1)
    ids = np.column_stack((np.full(4, old.TASK_MARKER), rng.integers(8, size=(4, old.STEPS))))
    cut = 37
    modified = ids.copy()
    modified[:, cut:] = (modified[:, cut:] + 3) % 8
    padded = ids.copy()
    padded[:, cut:] = old.PAD_MARKER
    worst = 0.0
    for seed in SEEDS:
        model = old.load_decoder(seed, "K1", digest)
        reference, varied, suffix_padded, shortened = [old.one_forward(model, x)
            for x in (ids, modified, padded, ids[:, :cut])]
        for name in reference:
            left = reference[name][:, :cut]
            require(np.array_equal(left, varied[name][:, :cut])
                    and np.array_equal(left, suffix_padded[name][:, :cut]), "causal shape fixture failed")
            worst = max(worst, float(np.max(np.abs(left - shortened[name]))))
    require(worst <= PLAN["short_prefix_tolerance"], "short prefix differs from native layout")
    return {"unseen_suffix_and_padding_bitwise": True, "short_prefix_max_abs": worst}


def develop():
    start = perf_counter()
    pins = source_commitments()
    inherited = {v["seed"] for v in old.SETUP["cohorts"].values()}
    e166 = load(ROOT.parent / "decoder_coordinate_e166" / "design.json")
    inherited.update(e166[q]["seed"] for q in ("fixture", "dev", "held"))
    new = {PLAN["fixture_seed"], PLAN["dev"]["seed"], PLAN["held"]["seed"]}
    require(len(new) == 3 and not (inherited & new), "new source seed domains overlap")
    fixture = generated_fixture()
    causal = frozen_causality_fixture()
    dev = old.episode(PLAN["dev"])
    encoded = encode_models(dev)
    diagnostics, maps, invalid = {}, {}, []
    for seed, (item, fingerprint) in encoded.items():
        this_seed, maps[seed] = {}, {}
        for branch in BRANCHES:
            A, result = normalize_map(item[branch])
            if not all(result["gate"].values()):
                invalid.append({"seed": seed, "branch": branch,
                                "misses": [g for g, ok in result["gate"].items() if not ok]})
            this_seed[branch] = result
            maps[seed][branch] = A
        diagnostics[seed] = {"branches": this_seed, "frozen_tensor_sha256": fingerprint}

    dev_fidelity = {}
    status = "source_rank_and_floor_gate_failed" if invalid else "held_authorized"
    if not invalid:
        for seed, (item, _) in encoded.items():
            dev_fidelity[seed] = {branch: covariant_path(item["logits"], item[branch], maps[seed][branch], dev.states[:, 1:])
                                  for branch in BRANCHES}
    require(pins == source_commitments(), "source commitments changed during development")
    elapsed = perf_counter() - start
    estimate = 4 * elapsed * (PLAN["held"]["episodes"] / PLAN["dev"]["episodes"]) + 5
    if not invalid and estimate >= PLAN["cpu_projected_held_limit"]:
        status = "cpu_profile_exceeds_registered_ceiling"
    map_pin = None
    if status == "held_authorized":
        path = emit("private_maps.json", {seed: {b: a.tolist() for b, a in pairs.items()} for seed, pairs in maps.items()})
        map_pin = digest(path)
    result = {
        "commitments": pins, "numerics_fixture": fixture, "frozen_causality": causal,
        "development_qualifications": diagnostics, "failed_dev_branches": invalid,
        "dev_covariance_fidelity": dev_fidelity, "dev_role_counts": {"episodes": len(dev.states)},
        "dev_episode_ids_private": prior.ids(dev), "private_map_sha256": map_pin,
        "status": status, "held_generated": False, "elapsed_seconds": elapsed,
        "projected_held_seconds": estimate, "runtime": prior.runtime(),
    }
    emit("qualification.json", result)
    print(json.dumps({"status": status, "held_generated": False, "failures": invalid}, sort_keys=True))


def gate(tables):
    raw = tables["native-route minus native-dense"][EARLY]
    whitened = tables["normalized-route minus normalized-dense"]
    interaction = tables["normalization gap interaction"][EARLY]
    absolute = tables["normalized-route minus native-route"][EARLY]
    outcomes = {
        "native_gap_replicated": raw["delta"] >= PLAN["native_dense_gap_floor_nats"]
            and raw["ci95"][0] > 0 and raw["favorable_seeds"] >= 2,
        "normalized_route_early_noninferior": whitened[EARLY]["ci95"][1] <= PLAN["normalized_gap_upper_nats"],
        "normalized_route_retained_noninferior": whitened[RETAINED]["ci95"][1] <= PLAN["normalized_gap_upper_nats"],
        "early_interaction_reduction": interaction["delta"] <= -PLAN["paired_interaction_improvement_floor_nats"]
            and interaction["ci95"][1] < 0 and interaction["favorable_seeds"] >= 2,
        "absolute_early_route_improvement": absolute["delta"] <= -PLAN["absolute_route_improvement_floor_nats"]
            and absolute["ci95"][1] < 0,
    }
    return {"criteria": outcomes, "passed": all(outcomes.values())}


def held():
    start = perf_counter()
    lock_path = ROOT / "receipts" / "qualification.json"
    lock = load(lock_path)
    require(lock["status"] == "held_authorized" and not lock["held_generated"], "held disabled by dev qualification")
    require(lock["commitments"] == source_commitments() and lock["runtime"] == prior.runtime(),
            "source or runtime changed after qualification")
    maps_path = ROOT / "receipts" / "private_maps.json"
    require(digest(maps_path) == lock["private_map_sha256"], "frozen development maps changed")
    saved = load(maps_path)
    panel = old.episode(PLAN["held"])
    keys = prior.ids(panel)
    require(not set(keys) & set(lock["dev_episode_ids_private"]), "held generation overlaps development")
    features = encode_models(panel)
    truth, labels = panel.emissions(), panel.states[:, 1:]
    per_seed, assertions = {}, {}
    for seed, (item, fingerprint) in features.items():
        require(fingerprint == lock["development_qualifications"][seed]["frozen_tensor_sha256"],
                "checkpoint tensors differ from development")
        assertions[seed] = {}
        for branch in BRANCHES:
            z, A = item[branch], np.array(saved[seed][branch])
            assertions[seed][branch] = covariant_path(item["logits"], z, A, labels)
            rates = PLAN["step"], PLAN["decay"]
            for style, x in (("native", z), ("normalized", z @ A)):
                pred = old.online(item["logits"], x, labels, *rates)
                require(np.array_equal(pred[:, 0], old.softmax(item["logits"][:, 0].astype(np.float64))),
                        "initial frozen probabilities differ")
                per_seed.setdefault(f"{style}-{branch}", []).append(prior.select_metrics(pred, truth, panel))
    tables = {name: {k: np.stack([m[k] for m in items]) for k in items[0]} for name, items in per_seed.items()}
    pairs = (("native-route", "native-dense"), ("normalized-route", "normalized-dense"),
             ("normalized-route", "native-route"), ("normalized-dense", "native-dense"))
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    intervals = {}
    for a, b in pairs:
        intervals[f"{a} minus {b}"] = {m: prior.interval(tables[a][m] - tables[b][m], rng, lower_is_better=not (
            (a, b) == ("native-route", "native-dense") or m.endswith("accuracy"))) for m in tables[a]}
    intervals["normalization gap interaction"] = {
        m: prior.interval((tables["normalized-route"][m] - tables["normalized-dense"][m])
                          - (tables["native-route"][m] - tables["native-dense"][m]), rng,
                          lower_is_better=not m.endswith("accuracy")) for m in tables["native-route"]
    }
    elapsed = perf_counter() - start + lock["elapsed_seconds"]
    require(elapsed <= PLAN["cpu_seconds_limit"] and source_commitments() == lock["commitments"],
            "held budget or frozen source preservation failed")
    result = {
        "dev_qualification_sha256": digest(lock_path), "cohort": prior.panel_summary(panel),
        "held_episode_set_sha256": sha256("".join(keys).encode()).hexdigest(),
        "covariant_fidelity": assertions, "paired_intervals": intervals, "outcome_gate": gate(intervals),
        "means": {k: {m: float(row.mean()) for m, row in v.items()} for k, v in tables.items()},
        "elapsed_dev_plus_held_seconds": elapsed, "earlier_studies_preserved": True,
    }
    emit("held.json", result)
    print(json.dumps({"outcome_gate": result["outcome_gate"], "held_episodes": len(keys),
                      "elapsed_seconds": elapsed}, sort_keys=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "held"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "dev":
        develop()
    else:
        held()
