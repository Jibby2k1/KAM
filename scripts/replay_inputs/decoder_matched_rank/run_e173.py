"""Prospectively matched-rank K1 feature trial, one offline CPU worker."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
RECEIPTS = ROOT / "receipts"
PREVIOUS = ROOT.parent
sys.path.insert(0, str(PREVIOUS / "decoder_prequential_e163"))
import experiment as old
import run as prior

PLAN = json.loads((ROOT / "design.json").read_bytes())
SEEDS = old.SETUP["seed_pairs"]
D, R, N = old.D, PLAN["rank"], old.N
BRANCHES = ("route", "dense")
STYLES = ("pca", "random")
EARLY = "early_post_switch_expected_nll"
LATE = "late_retained_expected_nll"
CORE = ("PROTOCOL.md", "design.json", "run_e173.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(name, item):
    prior.outfile(RECEIPTS / name, item)
    return digest(RECEIPTS / name)


def commitments():
    current = {name: digest(ROOT / name) for name in CORE}
    require(read(RECEIPTS / "design-lock.json")["source_sha256"] == current, "E173 source changed after lock")
    preserved = PLAN["preserved_inputs_sha256"]
    for name, expected in preserved.items():
        path = PREVIOUS / name
        require(digest(path) == expected, "previous input commitment changed")
        if path.name == "SHA256SUMS":
            for line in path.read_text().splitlines():
                expected_file, filename = line.split(maxsplit=1)
                require(digest(path.parent / filename) == expected_file, "previous replay package changed")
    return {"current": current, "preserved": preserved,
            "architecture": prior.architecture_pins(), "checkpoint_files": prior.assert_checkpoints()}


def prior_panel_specs():
    e166 = read(PREVIOUS / "decoder_coordinate_e166" / "design.json")
    e169 = read(PREVIOUS / "decoder_whitening_e169" / "design.json")
    return {**{f"E163-{key}": value for key, value in old.SETUP["cohorts"].items()},
            **{f"E166-{key}": e166[key] for key in ("fixture", "dev", "held")}, "E169-dev": e169["dev"]}


def old_episode_ids():
    specs = prior_panel_specs()
    prior_seeds = {x["seed"] for x in specs.values()}
    e166 = read(PREVIOUS / "decoder_coordinate_e166" / "design.json")
    prior_seeds.update((old.SETUP["exact_layout_fixture_seed"], old.SETUP["exact_layout_fixture_seed"] + 1,
                        old.SETUP["projection_seed"], old.SETUP["paired_interval_seed"], e166["paired_interval_seed"]))
    e169 = read(PREVIOUS / "decoder_whitening_e169" / "design.json")
    prior_seeds.update((e169["held"]["seed"], e169["fixture_seed"], e169["bootstrap_seed"]))
    fresh = {PLAN[key] for key in ("fixture_seed", "random_subspace_seed", "bootstrap_seed")}
    fresh.update(PLAN[stage]["seed"] for stage in ("dev", "held"))
    require(len(fresh) == 5 and not (fresh & prior_seeds), "E173 seed domains overlap")
    return {name: prior.ids(old.episode(spec)) for name, spec in specs.items()}


def encode(panel):
    base = old.fixed_projection()
    items = {}
    for seed in SEEDS:
        net = old.load_decoder(seed, "K1", digest)
        item, _ = old.encode(net, panel.states, base)
        require(not any(parameter.requires_grad for parameter in net.parameters()), "decoder must stay frozen")
        items[str(seed)] = item
    return items


def maxabs(x):
    return float(np.max(np.abs(x)))


def orthogonal(seed, d, r):
    q, triangular = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, r)), mode="reduced")
    return q * np.sign(np.diag(triangular))[None, :]


def spectrum(eigen):
    require(eigen[0] > 0 and eigen[-1] >= -1e-12 * eigen[0], "invalid second moment")
    return {"eigenvalues_descending": eigen.tolist(),
            "rank": int(np.count_nonzero(eigen > PLAN["rank_relative_cutoff"] * eigen[0])),
            "participation_ratio": float(eigen.sum() ** 2 / np.square(eigen).sum())}


def native_geometry(z, fit):
    rows = z.reshape(-1, D)
    S = rows.T @ rows / len(rows)
    eigen, V = np.linalg.eigh(S)
    eigen = eigen[::-1]
    summary = spectrum(eigen)
    summary.update({"lambda8_relative_to_top": float(eigen[R - 1] / eigen[0]),
                    "boundary_gap_ratio": float(eigen[R - 1] / eigen[R]) if eigen[R] > 0 else None,
                    "top8_mass_fraction": float(eigen[:R].sum() / eigen.sum())})
    if not fit:
        return S, summary, None
    Q = V[:, ::-1][:, :R].copy()
    Q *= np.sign(Q[np.argmax(np.abs(Q), axis=0), np.arange(R)])[None, :]
    residual = maxabs(S @ Q - Q * eigen[:R])
    require(residual <= PLAN["covariance_atol"], "PCA eigenpair residual exceeds tolerance")
    summary["pca_eigenpair_residual_max_abs"] = residual
    return S, summary, Q


def project(z, Q):
    raw = z @ Q
    norms = np.linalg.norm(raw, axis=-1, keepdims=True)
    return raw, norms, raw / np.maximum(norms, PLAN["row_norm_floor"])


def projected_geometry(z, S, Q):
    orth = maxabs(Q.T @ Q - np.eye(R))
    require(Q.shape == (D, R) and orth <= PLAN["orthogonality_atol"], "basis is not orthonormal 32 by 8")
    raw, norms, u = project(z, Q)
    raw_rows = raw.reshape(-1, R)
    unit_rows = u.reshape(-1, R)
    covariance = maxabs(raw_rows.T @ raw_rows / len(raw_rows) - Q.T @ S @ Q)
    roundtrip = maxabs(raw_rows @ Q.T @ Q - raw_rows)
    zeros = project(np.zeros((1, D)), Q)[2]
    require(np.isfinite(u).all() and np.count_nonzero(zeros) == 0
            and max(covariance, roundtrip) <= PLAN["covariance_atol"], "projected geometry or zero fidelity failed")
    eig = np.linalg.eigvalsh(unit_rows.T @ unit_rows / len(unit_rows))[::-1]
    svd = np.linalg.svd(unit_rows, compute_uv=False) ** 2 / len(unit_rows)
    svd_check = maxabs(eig - svd)
    checked = spectrum(eig)
    require(svd_check <= PLAN["covariance_atol"] and checked["rank"] == spectrum(svd)["rank"],
            "independent SVD or projected numerical rank readback differs")
    return u, {**checked, "orthogonality_max_abs": orth, "raw_covariance_max_abs": covariance,
               "raw_subspace_roundtrip_max_abs": roundtrip, "svd_spectrum_max_abs": svd_check,
               "below_norm_floor_rows": int(np.count_nonzero(norms < PLAN["row_norm_floor"])),
               "row_count": len(unit_rows)}


def online(base, features, labels):
    n, width, choices = base.shape
    dimension = features.shape[-1]
    weights = np.zeros((n, choices, dimension), dtype=np.float64)
    require(choices == N == 8 and dimension in (D, R) and weights.size == n * (256 if dimension == D else 64)
            and features.shape == (n, width, dimension) and labels.shape == (n, width), "online budget or shape mismatch")
    prob = np.empty((n, width, choices), dtype=np.float64)
    for t in range(width):
        x = features[:, t]
        pred = old.softmax(base[:, t] + np.einsum("ncd,nd->nc", weights, x))
        prob[:, t] = pred
        residual = old.EYE[labels[:, t]] - pred
        weights *= PLAN["decay"]
        weights += PLAN["rate"] * residual[:, :, None] * x[:, None, :]
    return prob, weights


def rotation_fidelity(base, features, labels, Q=None, raw=None):
    orth = orthogonal(PLAN["fixture_seed"], R, R)
    rotated = features @ orth
    if Q is not None:
        rotated_from_raw = project(raw, Q @ orth)[2]
        require(maxabs(rotated_from_raw - rotated) <= PLAN["trajectory_atol"], "normalization changes under basis rotation")
    p1, w1 = online(base, features, labels)
    p2, w2 = online(base, rotated, labels)
    summary = {"orthogonal_probability_max_abs": maxabs(p1 - p2),
               "orthogonal_head_roundtrip_max_abs": maxabs(w1 - w2 @ orth.T)}
    require(max(summary.values()) <= PLAN["trajectory_atol"], "orthogonal online covariance failed")
    return summary


def generated_fixture():
    start = perf_counter()
    spec = {**PLAN["dev"], "seed": PLAN["fixture_seed"], "episodes": PLAN["min_profile_size"]}
    panel = old.episode(spec)
    reduced = old.episode({**spec, "episodes": 2, "switches": [2, 4, 5]}, 8)
    exact = old.exact_bayes(reduced)
    enumeration = maxabs(exact - old.enumeration_reference(reduced))
    require(enumeration <= 1e-12, "exact count disagrees with independent permutation enumeration")
    changed = reduced.states.copy()
    changed[:, 4:] = (changed[:, 4:] + 1) % N
    altered = type(reduced)(changed, reduced.first_map, reduced.second_map, reduced.switches, reduced.spec)
    require(np.array_equal(exact[:, :4], old.exact_bayes(altered)[:, :4]), "exact count saw future labels")
    old.exact_bayes(panel)
    visible = np.column_stack((np.full(len(panel.states), old.TASK_MARKER), panel.states[:, :-1]))
    cut = 21
    future_edit, padding = visible.copy(), visible.copy()
    future_edit[:, cut:] = (future_edit[:, cut:] + 1) % N
    padding[:, cut:] = old.PAD_MARKER
    labels = panel.states[:, 1:]
    edited = labels.copy()
    edited[:, cut] = (edited[:, cut] + 1) % N
    synthetic = np.random.default_rng(PLAN["fixture_seed"]).normal(size=(len(labels), labels.shape[1], R))
    basis = old.fixed_projection()
    scores = {}
    for seed in SEEDS:
        net = old.load_decoder(seed, "K1", digest)
        native = old.one_forward(net, visible)
        short = old.one_forward(net, visible[:, :cut])
        alter = old.one_forward(net, future_edit)
        padded = old.one_forward(net, padding)
        prefix_error = 0.0
        for branch, original in native.items():
            expect = original[:, :cut]
            require(np.array_equal(expect, alter[branch][:, :cut]) and np.array_equal(expect, padded[branch][:, :cut]),
                    "causal feature responds to unseen suffix or right padding")
            prefix_error = max(prefix_error, maxabs(expect - short[branch]))
        require(prefix_error <= PLAN["short_prefix_atol"], "short prefix tolerance missed")
        base = native["logits"][:, 1:]
        check, _ = online(base, synthetic, labels)
        modified, _ = online(base, synthetic, edited)
        require(np.array_equal(check[:, :cut + 1], modified[:, :cut + 1])
                and not np.array_equal(check[:, cut + 1], modified[:, cut + 1]), "prequential label history order failed")
        for branch in BRANCHES:
            z, _ = old.norm_project(native[branch][:, 1:], basis)
            this, _ = online(base, z, labels)
            require(np.array_equal(this, old.online(base, z, labels, PLAN["rate"], PLAN["decay"])),
                    "native 32D update replay differs")
        scores[str(seed)] = {"short_prefix_max_abs": prefix_error,
                             **rotation_fidelity(base, synthetic, labels)}
    return {"checkpoints": scores, "fixture_episodes": len(panel.states),
            "count_enumeration_max_abs": enumeration, "count_prequential_future_guard_exact": True,
            "unseen_suffix_and_padding_exact": True,
            "predict_before_update_exact": True, "full32_update_replay_exact": True}, perf_counter() - start


def develop():
    start = perf_counter()
    pins = commitments()
    require(not (RECEIPTS / "held-outcome.json").exists(), "held opened before qualification")
    known = old_episode_ids()
    known_set = set().union(*map(set, known.values()))
    fixture, profile = generated_fixture()
    panel = old.episode(PLAN["dev"])
    ids = prior.ids(panel)
    require(not (set(ids) & known_set), "development episode collides with earlier study")
    encoded = encode(panel)
    common = orthogonal(PLAN["random_subspace_seed"], D, R)
    diagnostics, maps, failures = {}, {}, []
    for seed, item in encoded.items():
        diagnostics[seed], maps[seed] = {}, {}
        for branch in BRANCHES:
            z = item[branch]
            S, native, pca = native_geometry(z, fit=True)
            gaps = native["boundary_gap_ratio"]
            if native["lambda8_relative_to_top"] <= PLAN["rank_relative_cutoff"] or (gaps is not None and gaps < PLAN["pca_boundary_gap_floor"]):
                failures.append({"seed": seed, "branch": branch, "gate": "native_rank_or_pca_boundary"})
            maps[seed][branch] = pca.tolist()
            summary = {"native": native}
            for style, Q in (("pca", pca), ("random", common)):
                _, diagnostic = projected_geometry(z, S, Q)
                summary[style] = diagnostic
                if diagnostic["rank"] != R:
                    failures.append({"seed": seed, "branch": branch, "gate": style + "_rank"})
            diagnostics[seed][branch] = summary
    projected = PLAN["profile_slack_multiplier"] * profile * PLAN["held"]["episodes"] / fixture["fixture_episodes"]
    if projected > PLAN["projected_held_seconds_limit"]:
        failures.append({"gate": "projected_held_cpu_seconds"})
    require(commitments() == pins, "inputs changed during qualification")
    map_pin = None
    if not failures:
        map_pin = write("private-maps.json", {"pca": maps, "random": common.tolist()})
    qualification = {"input_commitments": pins, "runtime": prior.runtime(), "fixture": fixture,
                     "development_geometry": diagnostics, "declared_scalar_budgets": {"full32": 256, "reduced8": 64},
                     "development_episode_commitments_private": ids, "prior_panel_counts": {k: len(v) for k, v in known.items()},
                     "development_overlap_count": 0, "held_generated": False, "private_map_sha256": map_pin,
                     "gate_failures": failures, "projected_held_seconds": projected, "profile_fixture_seconds": profile,
                     "elapsed_seconds": perf_counter() - start, "status": "held_authorized" if not failures else "source_gate_stop"}
    new_pin = write("development-qualification.json", qualification)
    print(json.dumps({"qualification_sha256": new_pin, "status": qualification["status"],
                      "source_gate_failures": failures, "projected_held_seconds": projected, "held_generated": False}))


def metrics(p, truth, panel):
    score = prior.select_metrics(p, truth, panel)
    chosen = np.abs(p - p.max(axis=-1, keepdims=True)) <= 1e-14
    accuracy = (truth * chosen).sum(axis=-1) / chosen.sum(axis=-1)
    shifted, retained = np.flatnonzero(panel.switches >= 0), np.flatnonzero(panel.switches < 0)
    early = panel.switches[shifted, None] + np.arange(old.SETUP["switch_window"])
    score["early_post_switch_expected_accuracy"] = accuracy[shifted[:, None], early].mean(axis=1)
    score["late_retained_expected_accuracy"] = accuracy[retained, -old.SETUP["retained_window"]:].mean(axis=1)
    return score


def intervals(table):
    names = list(table["frozen"])
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    sample = {m: rng.integers(table["frozen"][m].shape[1], size=(PLAN["paired_bootstrap_draws"],
                         table["frozen"][m].shape[1])) for m in names}
    contrasts = {}

    def record(name, terms):
        contrasts[name] = {}
        for metric in names:
            diff = sum(coefficient * table[arm][metric] for coefficient, arm in terms)
            per_seed = diff.mean(axis=1)
            draws = diff.mean(axis=0)[sample[metric]].mean(axis=1)
            contrasts[name][metric] = {"delta": float(per_seed.mean()), "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
                                       "seed_deltas": per_seed.tolist(), "positive_seed_count": int(np.count_nonzero(per_seed > 0)),
                                       "negative_seed_count": int(np.count_nonzero(per_seed < 0))}

    for style in ("full32", "pca8", "random8"):
        record(style + " route-dense", ((1, style + "-route"), (-1, style + "-dense")))
    for style in ("pca8", "random8"):
        record(style + " route-dense interaction vs full32", ((1, style + "-route"), (-1, style + "-dense"),
                                                             (-1, "full32-route"), (1, "full32-dense")))
        for branch in BRANCHES:
            record(style + "-" + branch + " minus full32", ((1, style + "-" + branch), (-1, "full32-" + branch)))
    for arm in table:
        if arm not in ("frozen", "exact-count"):
            record(arm + " minus frozen", ((1, arm), (-1, "frozen")))
        if arm != "exact-count":
            record(arm + " minus exact-count", ((1, arm), (-1, "exact-count")))
    return contrasts


def decisions(stats, matched):
    margin, cap = PLAN["difference_floor_nats"], PLAN["noninferiority_upper_nats"]

    def gap(style):
        x = stats[style + " route-dense"][EARLY]
        return x["delta"] >= margin and x["ci95"][0] > 0 and x["positive_seed_count"] >= PLAN["minimum_seed_directions"]

    def gain(contrast):
        x = stats[contrast][EARLY]
        return x["delta"] <= -margin and x["ci95"][1] < 0

    native, pca, random = (gap(style) for style in ("full32", "pca8", "random8"))
    noninferiority = {m: stats["pca8 route-dense"][m]["ci95"][1] <= cap for m in (EARLY, LATE)}
    interaction = gain("pca8 route-dense interaction vs full32")
    improved = gain("pca8-route minus full32")
    return {"held_rank_8_everywhere": matched, "full32_gap_replicated": native,
            "pca8_residual_gap": matched and pca, "random8_residual_gap": matched and random,
            "pca8_early_and_retained_noninferiority": noninferiority, "pca8_gap_reduction_gate": interaction,
            "pca8_qualified_closure": matched and native and all(noninferiority.values()) and interaction,
            "pca8_absolute_route_improvement": matched and improved,
            "reduced_early_gain_vs_frozen": {f"{style}-{branch}": matched and gain(f"{style}-{branch} minus frozen")
                                             for style in ("pca8", "random8") for branch in BRANCHES}}


def held():
    start = perf_counter()
    qualification_path = RECEIPTS / "development-qualification.json"
    qualification = read(qualification_path)
    require(qualification["status"] == "held_authorized" and not qualification["held_generated"]
            and not (RECEIPTS / "held-outcome.json").exists(), "held stage is closed")
    pins = commitments()
    require(pins == qualification["input_commitments"] and prior.runtime() == qualification["runtime"],
            "frozen input or CPU runtime changed after seal")
    maps_path = RECEIPTS / "private-maps.json"
    require(digest(maps_path) == qualification["private_map_sha256"], "development projection seal differs")
    maps = read(maps_path)
    panel = old.episode(PLAN["held"])
    ids = prior.ids(panel)
    known = set().union(*map(set, old_episode_ids().values()), qualification["development_episode_commitments_private"])
    require(not (set(ids) & known), "held episode collides with development or previous studies")
    encoded = encode(panel)
    truth, labels = panel.emissions(), panel.states[:, 1:]
    by_arm, geometry = {}, {}
    count_prob = old.exact_bayes(panel)
    count_summary = metrics(count_prob, truth, panel)
    matched = True
    for seed, item in encoded.items():
        geometry[seed] = {}
        stock = old.softmax(item["logits"].astype(np.float64))
        predictions = {"frozen": stock}
        for branch in BRANCHES:
            z = item[branch]
            S, native, _ = native_geometry(z, fit=False)
            geometry[seed][branch] = {"native": native}
            predictions[f"full32-{branch}"], _ = online(item["logits"], z, labels)
            require(np.array_equal(predictions[f"full32-{branch}"], old.online(item["logits"], z, labels, PLAN["rate"], PLAN["decay"])),
                    "held 32D update differs from original E163")
            for style, basis in (("pca", maps["pca"][seed][branch]), ("random", maps["random"])):
                Q = np.asarray(basis, dtype=np.float64)
                u, diag = projected_geometry(z, S, Q)
                matched &= diag["rank"] == R
                diag.update(rotation_fidelity(item["logits"], u, labels, Q=Q, raw=z))
                geometry[seed][branch][style] = diag
                predictions[f"{style}8-{branch}"], _ = online(item["logits"], u, labels)
        for arm, prob in predictions.items():
            require(np.array_equal(prob[:, 0], stock[:, 0]), "first model prediction differs from common stock")
            by_arm.setdefault(arm, []).append(metrics(prob, truth, panel))
    by_arm["exact-count"] = [count_summary] * len(SEEDS)
    table = {arm: {m: np.stack([entry[m] for entry in rows]) for m in rows[0]} for arm, rows in by_arm.items()}
    stats = intervals(table)
    result = {"development_qualification_sha256": digest(qualification_path), "projection_seal_sha256": digest(maps_path),
              "input_commitments": pins, "cohort": prior.panel_summary(panel), "held_episode_set_sha256": sha256("".join(ids).encode()).hexdigest(),
              "held_overlap_count": 0, "held_geometry": geometry, "scalar_budgets": {"full32": 256, "reduced8": 64},
              "held_full32_exact_e163_update": True, "first_prediction_exact_frozen": True,
              "means": {key: {m: float(rows.mean()) for m, rows in value.items()} for key, value in table.items()},
              "paired_contrasts": stats, "decisions": decisions(stats, matched),
              "elapsed_dev_plus_held_seconds": qualification["elapsed_seconds"] + perf_counter() - start}
    require(result["elapsed_dev_plus_held_seconds"] <= PLAN["hard_cpu_seconds"] and commitments() == pins,
            "CPU budget or inherited input integrity failed")
    outcome_pin = write("held-outcome.json", result)
    print(json.dumps({"held_outcome_sha256": outcome_pin, "decisions": result["decisions"], "held_episodes": len(ids)}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "held"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    (develop if args.stage == "dev" else held)()
