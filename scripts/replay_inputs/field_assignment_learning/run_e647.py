"""Deterministic fit/held replay for the frozen generated E645 experiment."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import random

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits


SIDE = 33
SIZE = SIDE * SIDE
SEEDS = (645013, 645031, 645043, 645057, 645069, 645083, 645097, 645109)
DISTANCES = {"fit": range(1, 5), "development": (5, 6), "held-recombination": range(10, 15)}
ROLE_COUNTS = {"fit": 128, "development": 64, "held-recombination": 160, "held-expanded": 32, "unexposed": 32}
HELD = ("held-recombination", "held-expanded", "unexposed")
FITTED = ("ordered", "symmetric")
METHODS = (*FITTED, "ordered-field-swap", "bare", "literal", "positional", "oracle")
PROSPECTIVE = "3f7756ce1e22c80d437f90ffd9d26098085278f9991646ec05c335f62e3b7a89"
RIDGE = 1 / 32
TOLERANCE = 1e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_file(path):
    return sha256(path.read_bytes()).hexdigest()


def seal_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return sha_file(path)


def read_stage(pin):
    directory = Path(__file__).resolve().parent
    manifest = directory / "E647_STAGE.sha256"
    require(sha_file(manifest) == pin, "stage-manifest-pin")
    entries = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ")
        require(name not in entries and Path(name).name == name, "stage-manifest-path")
        entries[name] = digest
    require(set(entries) == {"PROSPECTIVE_E647.md", "run_e647.py", "fixture_e647.py"}, "stage-manifest-roster")
    require(entries["PROSPECTIVE_E647.md"] == PROSPECTIVE, "prospective-pin")
    require(all(sha_file(directory / name) == digest for name, digest in entries.items()), "stage-source-pin")


def stream(seed, domain):
    digest = sha256(f"kam-e645-v1|{seed}|{domain}".encode("ascii")).digest()
    return random.Random(int.from_bytes(digest, "big"))


def names(seed):
    aliases = list(range(SIDE))
    keys = list(range(SIDE, 2 * SIDE))
    stream(seed, "query").shuffle(aliases)
    stream(seed, "key").shuffle(keys)
    return np.array(aliases), np.array(keys)


def distance(a, b):
    forward = abs(a - b)
    return min(forward, SIDE - 1 - forward)


def groups_for(role):
    if role in DISTANCES:
        return tuple(pair for pair in combinations(range(SIDE - 1), 2) if distance(*pair) in DISTANCES[role])
    if role == "held-expanded":
        return tuple(tuple((i + offset) % (SIDE - 1) for offset in (0, 7, 15, 23))
                     for i in range(SIDE - 1))
    require(role == "unexposed", "unknown-role")
    return tuple((i, SIDE - 1) for i in range(SIDE - 1))


def audit_held_design():
    # Called only after fitting and receipt authentication.
    used_edges = {}
    for role in ROLE_COUNTS:
        groups = groups_for(role)
        require(len(groups) == len({tuple(sorted(group)) for group in groups}) == ROLE_COUNTS[role], "role-count")
        edges = {tuple(sorted(pair)) for group in groups for pair in combinations(group, 2)}
        require(not any(edges & prior for prior in used_edges.values()), "role-overlap")
        used_edges[role] = edges
    expanded_distances = {distance(*edge) for edge in used_edges["held-expanded"]}
    require(expanded_distances == {7, 8, 9, 15, 16}, "expanded-edge-distances")


@dataclass(frozen=True)
class Batch:
    q: np.ndarray
    k: np.ndarray
    target: np.ndarray
    rival: np.ndarray
    one_field: np.ndarray


def make_batch(seed, role):
    aliases, keys = names(seed)
    random_layout = stream(seed, "layouts-" + role)
    queries, banks, targets, rivals, one_fields = [], [], [], [], []
    groups = groups_for(role)
    require(len(groups) == ROLE_COUNTS[role], "source-role-count")
    for group in groups:
        for _ in range(2):
            rows, cols = list(group), list(group)
            random_layout.shuffle(rows)
            random_layout.shuffle(cols)
            bank = tuple(product(rows, cols))
            require(len(bank) == len(group)**2 == len(set(bank)), "complete-cartesian-bank")
            for a, b in (group[:2], group[:2][::-1]):
                queries.append((aliases[a], aliases[b]))
                banks.append([(keys[r], keys[c]) for r, c in bank])
                targets.append(bank.index((a, b)))
                rivals.append(bank.index((b, a)))
                one_field = [(r == a) != (c == b) for r, c in bank]
                require(sum(one_field) == 2 * (len(group) - 1), "one-field-count")
                require(len(bank) - 1 - sum(one_field) == (len(group) - 1)**2, "two-field-count")
                one_fields.append(one_field)
    batch = Batch(*map(np.asarray, (queries, banks, targets, rivals, one_fields)))
    audit_batch(batch, aliases, keys)
    return batch


def audit_batch(batch, aliases, keys):
    width = batch.k.shape[1]
    require(batch.q.shape == (len(batch.target), 2) and batch.k.shape == (len(batch.target), width, 2),
            "physical-shape")
    require(np.array_equal(batch.q[::2], batch.q[1::2, ::-1]), "query-orientation")
    require(np.array_equal(batch.k[::2], batch.k[1::2]), "query-bank-identity")
    require(np.array_equal(batch.target[::2], batch.rival[1::2]) and
            np.array_equal(batch.target[1::2], batch.rival[::2]), "reciprocal-ordinal")
    require(np.array_equal(batch.q[0::4], batch.q[2::4]) and
            np.array_equal(batch.q[1::4], batch.q[3::4]), "mirrored-layout-content")
    require(not np.any(batch.q[..., None, :] == batch.k), "literal-token-collision")
    dictionary = np.empty(SIDE, dtype=int)
    dictionary[aliases] = keys
    aligned = dictionary[batch.q]
    native = batch.k[np.arange(len(batch.target)), batch.target]
    reciprocal = batch.k[np.arange(len(batch.target)), batch.rival]
    require(np.array_equal(native, aligned) and np.array_equal(reciprocal, aligned[:, ::-1]),
            "opaque-label-alignment")
    expected_one_field = (batch.k == aligned[:, None, :]).sum(axis=2) == 1
    require(np.array_equal(batch.one_field, expected_one_field), "one-field-alignment")


def coordinates(q, k):
    a, b = q.T[:, :, None]
    r, c = (k - SIDE).transpose(2, 0, 1)
    return a * SIDE + r, b * SIDE + c, a * SIDE + c, b * SIDE + r


def direct_scores(weights, batch, method):
    ar, bc, ac, br = coordinates(batch.q, batch.k)
    flat = weights.ravel()
    if method == "ordered":
        return flat[ar] + flat[bc]
    if method == "ordered-field-swap":
        return flat[br] + flat[ac]
    require(method == "symmetric", "scoring-method")
    return ((flat[ar] + flat[bc]) + (flat[ac] + flat[br])) / 2


def losses_and_probs(logits, target):
    shifted = logits - logits.max(axis=1, keepdims=True)
    masses = np.exp(shifted)
    sums = masses.sum(axis=1)
    return np.log(sums) - shifted[np.arange(len(target)), target], masses / sums[:, None]


@dataclass(frozen=True)
class Design:
    local: np.ndarray
    features: np.ndarray
    active: np.ndarray
    target: np.ndarray


def build_design(batch, method):
    ar, bc, ac, br = coordinates(batch.q, batch.k)
    require(batch.k.shape[1] == 4 and method in FITTED, "fit-design-method-or-bank")
    # Every original fit bank exposes the four entries from its two-by-two
    # query-alias by key-name submatrix. Order by physical feature coordinates.
    local_raw = np.sort(np.stack((ar[:, 0], ar[:, 2], bc[:, 0], bc[:, 1]), axis=1), axis=1)
    require(np.all(np.diff(local_raw, axis=1) > 0), "fit-local-coordinates")
    def indicator(index):
        return (index[..., None] == local_raw[:, None, :]).astype(np.float64)
    feature = indicator(ar) + indicator(bc)
    if method == "symmetric":
        feature = (feature + indicator(ac) + indicator(br)) / 2
    require(np.all(feature.sum(axis=2) == 2) and np.all(feature.sum(axis=1) > 0), "fit-exposure-features")
    active = np.unique(local_raw)
    return Design(np.searchsorted(active, local_raw), feature, active, batch.target)


def objective(x, design, derivatives=False):
    logits = np.einsum("ncf,nf->nc", design.features, x[design.local])
    loss, probabilities = losses_and_probs(logits, design.target)
    value = float(loss.mean() + RIDGE / 2 * np.dot(x, x))
    if not derivatives:
        return value
    n = len(logits)
    mean = np.einsum("nc,ncf->nf", probabilities, design.features)
    targets = design.features[np.arange(n), design.target]
    gradient = RIDGE * x + np.bincount(design.local.ravel(), weights=(mean-targets).ravel() / n, minlength=len(x))
    centered = design.features - mean[:, None, :]
    gram = np.einsum("nc,ncf,ncg->nfg", probabilities, centered, centered) / n
    hessian = np.zeros((len(x), len(x)), dtype=np.float64)
    np.add.at(hessian, (design.local[:, :, None], design.local[:, None, :]), gram)
    hessian[np.diag_indices_from(hessian)] += RIDGE
    return value, gradient, hessian


def independent_gradient(weights, batch, method):
    # Direct score-then-feature accumulation, independent of the fit design.
    logits = direct_scores(weights, batch, method)
    loss, probs = losses_and_probs(logits, batch.target)
    factors = probs.copy()
    factors[np.arange(len(logits)), batch.target] -= 1
    factors /= len(logits)
    gradient = RIDGE * weights.ravel()
    indexes = coordinates(batch.q, batch.k)
    terms = indexes[:2] if method == "ordered" else indexes
    scale = 1.0 if method == "ordered" else 0.5
    for index in terms:
        np.add.at(gradient, index, scale * factors)
    value = float(loss.mean() + RIDGE / 2 * np.dot(weights.ravel(), weights.ravel()))
    return value, gradient


def fit_model(batch, method):
    design = build_design(batch, method)
    x = np.zeros(len(design.active), dtype=np.float64)
    accepted = 0
    lowest_hessian_eigenvalue = 1.0
    for _ in range(33):
        val, gradient, hessian = objective(x, design, derivatives=True)
        require(np.isfinite(val) and np.all(np.isfinite(gradient)), "nonfinite-fit")
        lowest_hessian_eigenvalue = min(lowest_hessian_eigenvalue, float(np.linalg.eigvalsh(hessian)[0]))
        if np.linalg.norm(gradient) <= TOLERANCE:
            break
        require(accepted < 32, "newton-cap")
        step = cho_solve(cho_factor(hessian, check_finite=True), -gradient)
        descent = float(np.dot(gradient, step))
        require(descent < 0, "descent-check")
        for backtrack in range(32):
            scale = 0.5**backtrack
            trial = x + scale * step
            if objective(trial, design) <= val + 0.0001 * scale * descent:
                x = trial
                accepted += 1
                break
        else:
            raise ValueError("armijo-stop")

    full = np.zeros(SIZE, dtype=np.float64)
    full[design.active] = x
    weights = full.reshape(SIDE, SIDE)
    independently_scored = direct_scores(weights, batch, method)
    design_scores = np.einsum("ncf,nf->nc", design.features, x[design.local])
    require(np.max(np.abs(independently_scored - design_scores)) <= 1e-14, "fit-logit-replay")
    direct_value, direct_grad = independent_gradient(weights, batch, method)
    full_grad = np.zeros_like(full)
    full_grad[design.active] = gradient
    require(np.max(np.abs(full_grad - direct_grad)) <= 1e-13, "analytic-gradient-disagreement")
    require(abs(val - direct_value) <= 1e-14, "objective-replay")
    grad_norm = float(np.linalg.norm(direct_grad))
    require(grad_norm <= TOLERANCE and lowest_hessian_eigenvalue >= RIDGE - 1e-13,
            "stationarity-or-curvature")
    inactive = np.setdiff1d(np.arange(SIZE), design.active)
    require(np.all(full[inactive] == 0) and np.all(direct_grad[inactive] == 0), "inactive-coordinates")
    return weights, {
        "steps": accepted, "active_coordinates": len(design.active),
        "inactive_coordinates_exact_zero": len(inactive), "objective": direct_value,
        "independent_gradient_norm": grad_norm, "hessian_min_eigenvalue": lowest_hessian_eigenvalue,
        "floating_gradient_gap_diagnostic": grad_norm**2 / (2 * RIDGE),
    }


def scalar_audit(weights, seed):
    lo, hi = 0.0, 0.25
    for _ in range(100):
        midpoint = (lo + hi) / 2
        if 4 * midpoint < 1 / (1 + math.exp(9 * midpoint)):
            lo = midpoint
        else:
            hi = midpoint
    z = (lo + hi) / 2
    aliases, keys = names(seed)
    latent = weights[np.ix_(aliases, keys - SIDE)]
    exact_model = np.zeros_like(latent)
    exact_model[np.arange(SIDE - 1), np.arange(SIDE - 1)] = 8 * z
    for a, b in groups_for("fit"):
        exact_model[a, b] = exact_model[b, a] = -z
    maximum_error = float(np.max(np.abs(latent - exact_model)))
    stationarity = float(np.max(np.abs(-4 * latent[exact_model < 0] -
                                     1 / (1 + np.exp(9 * -latent[exact_model < 0])))))
    require(maximum_error <= 1e-8 and stationarity <= 1e-9, "scalar-optimum")
    require(np.all(latent[exact_model == 0] == 0) and
            np.all(latent[exact_model > 0] > 0) and np.all(latent[exact_model < 0] < 0), "scalar-signed-mask")
    return {"z": z, "matched_diagonal_8z": 8*z, "max_entry_error": maximum_error,
            "max_scalar_stationary_residual": stationarity}


def controls(batch, seed, ordered, symmetric):
    aliases, keys = names(seed)
    alias_to_key = np.empty(SIDE, dtype=int)
    alias_to_key[aliases] = keys
    return {
        "ordered": direct_scores(ordered, batch, "ordered"),
        "symmetric": direct_scores(symmetric, batch, "symmetric"),
        "ordered-field-swap": direct_scores(ordered, batch, "ordered-field-swap"),
        "bare": np.zeros(batch.k.shape[:2], dtype=np.float64),
        "literal": (batch.q[:, None, :] == batch.k).sum(axis=2).astype(np.float64),
        "positional": np.broadcast_to(-np.arange(batch.k.shape[1], dtype=np.float64), batch.k.shape[:2]),
        "oracle": (alias_to_key[batch.q][:, None, :] == batch.k).sum(axis=2).astype(np.float64),
    }


def metrics(scores, batch):
    require(scores.shape == batch.k.shape[:2] and len(scores) % 4 == 0 and np.isfinite(scores).all(),
            "metrics-geometry")
    index = np.arange(len(scores))
    native = scores[index, batch.target]
    reciprocal = native - scores[index, batch.rival]
    all_except_target = scores.copy()
    all_except_target[index, batch.target] = -np.inf
    top = native - all_except_target.max(axis=1)
    one = native - np.where(batch.one_field, scores, -np.inf).max(axis=1)
    nll, _ = losses_and_probs(scores, batch.target)
    def range_summary(values):
        return dict(min=float(values.min()), mean=float(values.mean()), max=float(values.max()))
    return {
        "families": len(scores) // 4, "views": len(scores), "strict_top1_views": int((top > 0).sum()),
        "strict_top1_families": int((top > 0).reshape(-1, 4).all(axis=1).sum()),
        "target_top_score_tied_views": int((top == 0).sum()),
        "strict_reciprocal_views": int((reciprocal > 0).sum()),
        "strict_reciprocal_families": int((reciprocal > 0).reshape(-1, 4).all(axis=1).sum()),
        "target_reciprocal_tied_views": int((reciprocal == 0).sum()),
        "strict_one_field_views": int((one > 0).sum()), "target_one_field_tied_views": int((one == 0).sum()),
        "strict_transposed_rival_top1_views": int((scores[index, batch.rival] >
            np.where(np.arange(scores.shape[1])[None, :] != batch.rival[:, None], scores, -np.inf)
            .max(axis=1)).sum()),
        "full_top1_gap": range_summary(top), "reciprocal_gap": range_summary(reciprocal),
        "one_field_gap": range_summary(one), "mean_nll": float(nll.mean()),
    }


def pool(by_seed):
    combined = {}
    for role in next(iter(by_seed.values())):
        combined[role] = {}
        for method in METHODS:
            records = [panel[role][method] for panel in by_seed.values()]
            stat = {key: sum(row[key] for row in records) for key in records[0] if type(records[0][key]) is int}
            def average(key_path):
                values = [row[key_path[0]] if len(key_path) == 1 else row[key_path[0]][key_path[1]]
                          for row in records]
                return sum(value * row["views"] for value, row in zip(values, records)) / stat["views"]
            stat["mean_nll"] = average(("mean_nll",))
            for gap in ("full_top1_gap", "reciprocal_gap", "one_field_gap"):
                stat[gap] = dict(min=min(row[gap]["min"] for row in records), mean=average((gap, "mean")),
                                 max=max(row[gap]["max"] for row in records))
            combined[role][method] = stat
    return combined


def assure_controls(batch, scores, result):
    widths = len(batch.q)
    require(result["oracle"]["strict_top1_views"] == widths, "oracle-stop")
    require(all(result[method]["target_top_score_tied_views"] == widths for method in ("bare", "literal")),
            "zero-information-controls")
    require(result["positional"]["strict_reciprocal_families"] == 0, "position-control")
    sym = scores["symmetric"]
    require(np.array_equal(sym[::2].view(np.uint64), sym[1::2].view(np.uint64)) and
            result["symmetric"]["target_reciprocal_tied_views"] == widths, "symmetric-invariance")


def alter_unseen_edge(ordered, fit_batch, recombination, seed):
    a, b = groups_for("held-recombination")[0]
    aliases, keys = names(seed)
    index_ab = (aliases[a], keys[b] - SIDE)
    index_ba = (aliases[b], keys[a] - SIDE)
    require(ordered[index_ab] == ordered[index_ba] == 0, "target-edge-fit-exposure")
    alternative = ordered.copy()
    alternative[index_ab] = alternative[index_ba] = 1 + max(
        ordered[aliases[a], keys[a] - SIDE], ordered[aliases[b], keys[b] - SIDE],
    )
    original_scores = direct_scores(ordered, fit_batch, "ordered")
    alternate_scores = direct_scores(alternative, fit_batch, "ordered")
    require(np.array_equal(original_scores.view(np.uint64), alternate_scores.view(np.uint64)),
            "fit-equivalence-stop")
    witness_batch = Batch(*(value[:4] for value in (recombination.q, recombination.k, recombination.target,
                                                    recombination.rival, recombination.one_field)))
    witness = metrics(direct_scores(alternative, witness_batch, "ordered"), witness_batch)
    require(witness["strict_transposed_rival_top1_views"] == 4, "alternate-order-stop")
    penalty = RIDGE / 2 * float(np.sum(alternative**2 - ordered**2))
    require(penalty > 0, "ridge-counterexample")
    return {"fit_logits_unchanged_bitwise": original_scores.size, "witness_views": 4,
            "strict_transpose_top1_views": witness["strict_transposed_rival_top1_views"],
            "mean_original_target_margin_against_transpose": witness["reciprocal_gap"]["mean"],
            "ridge_penalty_increase": penalty}


def fit(stage_pin, output):
    fit_results, dev_results, fits = {}, {}, []
    for seed in SEEDS:
        fit_batch = make_batch(seed, "fit")
        opened = {method: fit_model(fit_batch, method) for method in FITTED}
        weights = [opened[method][0] for method in FITTED]
        fit_results[str(seed)] = {method: opened[method][1] for method in FITTED}
        fit_results[str(seed)]["ordered_scalar_crosscheck"] = scalar_audit(weights[0], seed)
        fits.append(weights)
        dev_batch = make_batch(seed, "development")
        scores = controls(dev_batch, seed, *weights)
        result = {method: metrics(scores[method], dev_batch) for method in METHODS}
        assure_controls(dev_batch, scores, result)
        dev_results[str(seed)] = {"development": result}
    output.mkdir(mode=0o700)
    weight_path = output / "fit-weights.npz"
    np.savez(weight_path, weights=np.asarray(fits, dtype="<f8"))
    receipt = {
        "study": "kam-e647-field-assignment-learning-v1", "status": "fit-and-development-replay-complete",
        "stage_sha256": stage_pin, "prospect_sha256": PROSPECTIVE, "generated_only": True,
        "weight_sha256": sha_file(weight_path), "seeds": list(SEEDS), "fit_methods": list(FITTED),
        "fitted_parameters_per_method": SIZE, "fit_families_per_panel": 128, "fit_views_per_panel": 512,
        "fit_complete_candidates_per_view": 4, "ridge": RIDGE, "development_only_validation": True,
        "held_materialized": False, "fit_by_seed": fit_results,
        "development_pooled": pool(dev_results)["development"], "development_by_seed": dev_results,
    }
    return seal_json(output / "fit.safe.json", receipt)


def held(stage_pin, fitted, fit_pin, output):
    fit_path = fitted / "fit.safe.json"
    require(sha_file(fit_path) == fit_pin, "fit-receipt-pin")
    receipt = json.loads(fit_path.read_text())
    expected = {
        "study": "kam-e647-field-assignment-learning-v1", "status": "fit-and-development-replay-complete",
        "stage_sha256": stage_pin, "prospect_sha256": PROSPECTIVE, "generated_only": True,
        "seeds": list(SEEDS), "fit_methods": list(FITTED), "fit_families_per_panel": 128,
        "fit_views_per_panel": 512, "fit_complete_candidates_per_view": 4,
        "ridge": RIDGE, "development_only_validation": True, "held_materialized": False,
    }
    require(all(receipt.get(k) == v for k, v in expected.items()), "fit-scope")
    weights_path = fitted / "fit-weights.npz"
    require(sha_file(weights_path) == receipt["weight_sha256"], "weight-pin")
    with np.load(weights_path, allow_pickle=False) as package:
        require(package.files == ["weights"], "weight-roster")
        weights = package["weights"]
    require(weights.dtype == "<f8" and weights.shape == (len(SEEDS), 2, SIDE, SIDE) and
            np.all(np.isfinite(weights)), "weight-geometry")
    for seed in SEEDS:
        require(all(receipt["fit_by_seed"][str(seed)][method]["independent_gradient_norm"] <= TOLERANCE
                    for method in FITTED), "fit-stationarity-receipt")
    audit_held_design()
    by_seed, alternate_by_seed, decisions = {}, {}, []
    for seed, (ordered, symmetric) in zip(SEEDS, weights):
        by_seed[str(seed)] = {}
        for role in HELD:
            batch = make_batch(seed, role)
            scores = controls(batch, seed, ordered, symmetric)
            result = {method: metrics(scores[method], batch) for method in METHODS}
            assure_controls(batch, scores, result)
            primary = result["ordered"]
            if role == "unexposed":
                decisions.append(primary["strict_top1_families"] == 0 and
                                 primary["target_top_score_tied_views"] == primary["views"] and
                                 primary["strict_reciprocal_views"] == primary["views"] and
                                 primary["target_one_field_tied_views"] == primary["views"])
            else:
                decisions.append(100 * primary["strict_top1_families"] >= 99 * primary["families"] and
                                 primary["strict_one_field_views"] == primary["views"] and
                                 primary["strict_reciprocal_views"] == primary["views"] and
                                 result["ordered-field-swap"]["strict_transposed_rival_top1_views"] ==
                                 primary["views"])
            by_seed[str(seed)][role] = result
            if role == "held-recombination":
                alternate_by_seed[str(seed)] = alter_unseen_edge(ordered, make_batch(seed, "fit"), batch, seed)
    output.mkdir(mode=0o700)
    return seal_json(output / "held.safe.json", {
        "study": "kam-e647-field-assignment-learning-v1", "status": "complete-generated-held-assessment",
        "stage_sha256": stage_pin, "fit_receipt_sha256": fit_pin, "weight_sha256": receipt["weight_sha256"],
        "prospect_sha256": PROSPECTIVE, "generated_only": True, "paired_replication_units": len(SEEDS),
        "strict_registered_decision_passed": all(decisions),
        "per_panel_role_decisions_passed": sum(decisions), "per_panel_role_decisions_expected": len(decisions),
        "held_roles_pooled": pool(by_seed), "held_roles_by_seed": by_seed, "counterexample": alternate_by_seed,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-sha256", required=True)
    sub = parser.add_subparsers(dest="phase", required=True)
    for phase in ("fit", "held"):
        command = sub.add_parser(phase)
        command.add_argument("--output", type=Path, required=True)
        if phase == "held":
            command.add_argument("--fitted", type=Path, required=True)
            command.add_argument("--fit-sha256", required=True)
    args = parser.parse_args()
    read_stage(args.stage_sha256)
    with threadpool_limits(limits=1, user_api="blas"):
        digest = (fit(args.stage_sha256, args.output) if args.phase == "fit" else
                  held(args.stage_sha256, args.fitted, args.fit_sha256, args.output))
    print(digest)


if __name__ == "__main__":
    main()
