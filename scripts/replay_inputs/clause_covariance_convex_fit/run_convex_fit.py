"""Certify direct ridge-logistic covariance fits and compare matched AdamW controls."""

from argparse import ArgumentParser
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

STUDY = "kam-clause-covariance-convex-fit-v1"
PROTOCOL_SHA256 = "053289fc555f60030990b65063050ef60cec541391908600d7fa0590b7a18123"
PARAMETERIZATION_SHA256 = "b861196d5edaf10cbbcc255367e7f649dec07956815c67dd3347b23664ae799d"
OLD_SELECTION_SHA256 = "165c096272efd6f4c0780191ee3476f4bcc36c50f7929dd7c89568decb5c8fe3"
DEV_SEEDS = tuple(range(731550, 731554))
MAIN_SEEDS = tuple(range(731561, 731573))
RIDGES = (1e-4, 1e-3, 1e-2)
DEFAULT_RIDGE = 1e-3
ADAM_RATE, ADAM_DECAY = .045, .001
ARMS = ("full_adamw", "direct_adamw", "convex_ridge")
CERTIFICATE_MAX = 1e-8
MAX_NEWTON_STEPS, MAX_BACKTRACKS = 100, 50
ARMIJO = 1e-4
RESAMPLES, BOOTSTRAP_SEED, NI_FLOOR = 20_000, 901238, -.02


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_pinned(path, expected):
    data = path.read_bytes()
    require(sha(data) == expected, f"Pinned SHA-256 differs for {path.name}")
    return data


def code_sha():
    return sha(Path(__file__).read_bytes())


def parameterization_runner(path):
    body = read_pinned(path, PARAMETERIZATION_SHA256)
    spec = importlib.util.spec_from_file_location("convex_fit_frozen_parameterization", path)
    require(spec is not None and spec.loader is not None, "Cannot import frozen parameterization helper")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(body, str(path), "exec"), module.__dict__)
    return module


def check_prior_rate(path):
    old = json.loads(read_pinned(path, OLD_SELECTION_SHA256))
    rates = old["selected_rates"]
    require(old["study"] == "kam-generated-covariance-parameterization-v1" and old["phase"] == "dev-select"
            and rates["full"] == rates["direct_matrix"] == ADAM_RATE, "Old independent choice did not select 0.045")


def signed_features(probe, panel, layout):
    raw = probe.difference(layout, panel.valid).flatten(1)
    return raw * panel.target.double()[:, None]


def training_design(probe, panel):
    layout = torch.where(panel.train_use_second[:, None, None, None], panel.relabeled_values(), panel.values)
    return signed_features(probe, panel, layout), (panel.target * panel.stock).double()


def objective(features, offset, coeff, ridge):
    margins = features @ coeff + offset
    data = torch.logaddexp(torch.zeros_like(margins), -margins).mean()
    return data + ridge / 2 * (coeff @ coeff), data


def analytic(features, offset, coeff, ridge):
    margins = features @ coeff + offset
    bad = torch.sigmoid(-margins)
    curvature = bad * torch.sigmoid(margins)
    gradient = -(features.T @ bad) / len(features) + ridge * coeff
    hessian = (features.T @ (curvature[:, None] * features)) / len(features)
    hessian.diagonal().add_(ridge)
    return gradient, hessian


def snapshot(features, offset, coeff, ridge):
    value, loss = objective(features, offset, coeff, ridge)
    gradient, _ = analytic(features, offset, coeff, ridge)
    grad_squared = float(gradient @ gradient)
    return {"ridge": ridge, "training_nll": float(loss), "training_objective": float(value),
            "gradient_norm": grad_squared**.5, "strong_convex_objective_gap_upper_bound": grad_squared / (2 * ridge)}


@torch.no_grad()
def solve(features, offset, ridge, *, tolerance=CERTIFICATE_MAX):
    require(features.ndim == 2 and features.shape[0] == offset.numel() and offset.ndim == 1
            and features.dtype == offset.dtype == torch.float64 and features.shape[0] > 0
            and bool(torch.isfinite(features).all() and torch.isfinite(offset).all())
            and ridge > 0 and tolerance > 0, "Invalid FP64 ridge-logistic problem")
    coefficients = features.new_zeros(features.shape[1])
    backtracks = 0
    for step in range(MAX_NEWTON_STEPS + 1):
        value, _ = objective(features, offset, coefficients, ridge)
        gradient, hessian = analytic(features, offset, coefficients, ridge)
        bound = float(gradient @ gradient) / (2 * ridge)
        require(bool(torch.isfinite(gradient).all() and torch.isfinite(hessian).all() and torch.isfinite(value)),
                "Nonfinite Newton state")
        if bound <= tolerance:
            return coefficients, snapshot(features, offset, coefficients, ridge) | {
                "newton_updates": step, "backtracking_halvings": backtracks}
        require(step < MAX_NEWTON_STEPS, "Newton limit exceeded before the strong-convexity certificate")
        lower, cholesky_info = torch.linalg.cholesky_ex(hessian, check_errors=False)
        require(int(cholesky_info) == 0, "Ridge Hessian is not positive definite in FP64")
        descent = -torch.cholesky_solve(gradient[:, None], lower).squeeze(1)
        directional_gradient = gradient @ descent
        require(bool(torch.isfinite(descent).all()) and float(directional_gradient) < 0,
                "A finite descent step was not available")
        for halves in range(MAX_BACKTRACKS + 1):
            fraction = 2. ** -halves
            candidate = coefficients + fraction * descent
            candidate_value, _ = objective(features, offset, candidate, ridge)
            if torch.isfinite(candidate_value) and candidate_value <= value + ARMIJO * fraction * directional_gradient:
                coefficients = candidate
                backtracks += halves
                break
        else:
            raise ValueError("Newton backtracking failed before the certificate")
    raise AssertionError("Unreachable Newton loop exit")


def ridge_code(ridge):
    return f"{ridge:.4f}"


def choose_ridge(counts):
    return min(RIDGES, key=lambda ridge: (-counts[ridge_code(ridge)], ridge != DEFAULT_RIDGE, ridge))


def roster(selected):
    if selected is None:
        return tuple(("convex_ridge", ridge) for ridge in RIDGES)
    return (("full_adamw", ADAM_RATE), ("direct_adamw", ADAM_RATE), ("convex_ridge", selected))


def weight_file(seed, arm, setting, age):
    return f"{seed}-{arm}-{setting:.4f}-{age:04d}.pt"


def saved_checkpoint(root, name, state):
    artifact = root / name
    torch.save(state, artifact)
    artifact.chmod(0o600)
    return sha(artifact.read_bytes())


def generate_train(reference, seed, phase, latent):
    return reference.make_panel(seed, f"{STUDY}:{phase}:train", reference.TRAIN_LENGTHS,
                                reference.TRAIN_FAMILIES, latent, train=True)


def adam_model(parameterization, reference, arm, seed):
    return parameterization.new_model(reference, {"full_adamw": "full", "direct_adamw": "direct_matrix"}[arm], seed)


def fit_stage(parameterization, reference, root, phase, seeds, configs, selection_pin):
    root.mkdir(mode=0o700)
    latent = reference.directions()
    probe = parameterization.DirectMatrix(reference.DIM).double()
    fits, weights, all_certificates = {}, {}, {}
    for seed in seeds:
        panel = generate_train(reference, seed, phase, latent)
        x, offset = training_design(probe, panel)
        fits[str(seed)] = {"panel_sha256": panel.digest(), "fp64_design_sha256": reference.tensor_digest(x, offset)}
        for arm, setting in configs:
            if arm == "convex_ridge":
                for age in reference.AGES:
                    coeff, cert = solve(x[:age], offset[:age], setting)
                    filename = weight_file(seed, arm, setting, age)
                    weights[filename] = saved_checkpoint(root, filename, {"coefficients": coeff, "certificate": cert})
                    all_certificates[filename] = cert
                continue
            model = adam_model(parameterization, reference, arm, seed)
            optimizer = torch.optim.AdamW(model.parameters(), lr=ADAM_RATE, weight_decay=ADAM_DECAY)
            for before in range(0, reference.TRAIN_FAMILIES, reference.BATCH):
                age = before + reference.BATCH
                parameterization.train_one(reference, model, optimizer, panel.take(slice(before, age)))
                if age in reference.AGES:
                    filename = weight_file(seed, arm, setting, age)
                    weights[filename] = saved_checkpoint(root, filename, {"state_dict": model.state_dict()})
    return reference.write_json(root / "fit-lock.json", {
        "study": STUDY, "phase": phase, "protocol_sha256": PROTOCOL_SHA256, "implementation_sha256": code_sha(),
        "parameterization_sha256": PARAMETERIZATION_SHA256, "reference_sha256": parameterization.RUNNER_SHA256,
        "old_selection_sha256": OLD_SELECTION_SHA256, "ridge_selection_sha256": selection_pin,
        "torch_version": str(torch.__version__), "threads": torch.get_num_threads(), "seeds": list(seeds),
        "ages": list(reference.AGES), "configs": [[arm, setting] for arm, setting in configs],
        "latent_sha256": reference.tensor_digest(latent), "training_inputs": fits,
        "checkpoints_sha256": weights, "convex_certificates": all_certificates}, 0o600)


def independent_certificate(x, offset, coeff, ridge, stored):
    require(coeff.shape == (x.shape[1],) and coeff.dtype == torch.float64 and bool(torch.isfinite(coeff).all())
            and stored["ridge"] == ridge, "Invalid sealed direct coefficient shape or penalty")
    # Different derivative path from the optimizer: autograd through logsigmoid.
    with torch.enable_grad():
        weights = coeff.detach().clone().requires_grad_(True)
        logits = torch.mv(x, weights) + offset
        nll = -torch.nn.functional.logsigmoid(logits).mean()
        loss = nll + (ridge / 2) * weights.square().sum()
        gradient, = torch.autograd.grad(loss, weights)
    bound = float(gradient @ gradient) / (2 * ridge)
    recomputed = {"training_objective": float(loss.detach()), "training_nll": float(nll.detach()),
                  "gradient_norm": float(gradient.norm()), "strong_convex_objective_gap_upper_bound": bound}
    require(all(math.isfinite(value) for value in recomputed.values())
            and bound <= CERTIFICATE_MAX and stored["strong_convex_objective_gap_upper_bound"] <= CERTIFICATE_MAX
            and all(math.isclose(value, stored[key], rel_tol=1e-9, abs_tol=2e-13) for key, value in recomputed.items()),
            "Independent ridge certificate did not reproduce or pass")
    require(type(stored["newton_updates"]) is int and 0 <= stored["newton_updates"] <= MAX_NEWTON_STEPS
            and type(stored["backtracking_halvings"]) is int
            and 0 <= stored["backtracking_halvings"] <= MAX_BACKTRACKS * stored["newton_updates"],
            "Invalid sealed Newton step counts")
    return recomputed


def authenticate_fits(parameterization, reference, root, fit_sha, phase, seeds, configs, selection_pin):
    lock = json.loads(read_pinned(root / "fit-lock.json", fit_sha))
    expected = {weight_file(seed, arm, setting, age) for seed in seeds for arm, setting in configs for age in reference.AGES}
    expected_convex = {weight_file(seed, arm, setting, age) for seed in seeds for arm, setting in configs
                       if arm == "convex_ridge" for age in reference.AGES}
    require(lock["study"] == STUDY and lock["phase"] == phase and lock["protocol_sha256"] == PROTOCOL_SHA256
            and lock["implementation_sha256"] == code_sha() and lock["parameterization_sha256"] == PARAMETERIZATION_SHA256
            and lock["reference_sha256"] == parameterization.RUNNER_SHA256 and lock["ridge_selection_sha256"] == selection_pin
            and lock["old_selection_sha256"] == OLD_SELECTION_SHA256
            and lock["ages"] == list(reference.AGES) and lock["seeds"] == list(seeds)
            and lock["configs"] == [[arm, setting] for arm, setting in configs]
            and lock["torch_version"] == str(torch.__version__) and lock["threads"] == torch.get_num_threads()
            and set(lock["training_inputs"]) == set(map(str, seeds)) and set(lock["checkpoints_sha256"]) == expected
            and set(lock["convex_certificates"]) == expected_convex,
            "Fit manifest does not match the frozen experiment")
    # Authenticate every checkpoint before replaying training certificates or creating a fresh role.
    states = {filename: torch.load(io.BytesIO(read_pinned(root / filename, lock["checkpoints_sha256"][filename])),
                                   map_location="cpu", weights_only=True) for filename in sorted(expected)}
    latent = reference.directions()
    require(lock["latent_sha256"] == reference.tensor_digest(latent), "Fixed latent direction does not match")
    models, certs = {}, {}
    probe = parameterization.DirectMatrix(reference.DIM).double()
    for seed in seeds:
        pane = generate_train(reference, seed, phase, latent)
        x, offset = training_design(probe, pane)
        registered = lock["training_inputs"][str(seed)]
        require(pane.digest() == registered["panel_sha256"] and reference.tensor_digest(x, offset) == registered["fp64_design_sha256"],
                "Recomputed nested training source or covariance design differs")
        for arm, setting in configs:
            for age in reference.AGES:
                filename = weight_file(seed, arm, setting, age)
                state = states[filename]
                if arm == "convex_ridge":
                    require(set(state) == {"coefficients", "certificate"} and state["certificate"] == lock["convex_certificates"][filename],
                            "Ridge archive certificate does not match its fit lock")
                    certs[filename] = independent_certificate(x[:age], offset[:age], state["coefficients"], setting,
                                                             state["certificate"])
                    model = state["coefficients"]
                else:
                    require(set(state) == {"state_dict"} and all(bool(torch.isfinite(value).all())
                                                                for value in state["state_dict"].values()),
                            "Missing or nonfinite AdamW parameters")
                    model = adam_model(parameterization, reference, arm, seed)
                    model.load_state_dict(state["state_dict"], strict=True)
                models[(seed, arm, setting, age)] = model
    return latent, models, lock["convex_certificates"], certs


def scoring_design(probe, panel):
    x = torch.stack((signed_features(probe, panel, panel.values),
                     signed_features(probe, panel, panel.relabeled_values())), dim=1)
    return x, (panel.target * panel.stock).double()


@torch.no_grad()
def read_margins(parameterization, reference, arm, model, panel, signed_design):
    if arm == "convex_ridge":
        x, offset = signed_design
        margins = x @ model + offset[:, None]
    else:
        rows = []
        for start in range(0, len(panel.target), 128):
            chunk = panel.take(slice(start, start + 128))
            first = parameterization.signed_margins(reference, model, chunk, chunk.values)
            second = parameterization.signed_margins(reference, model, chunk, chunk.relabeled_values())
            rows.append(torch.stack((first, second), dim=1).double())
        margins = torch.cat(rows)
    require(bool(torch.isfinite(margins).all()), "Nonfinite held candidate logit")
    return margins


def auth_report(optimizer_cert, independent):
    require(set(optimizer_cert) == set(independent) and len(independent) > 0, "The ridge certificate roster is incomplete")
    field = "strong_convex_objective_gap_upper_bound"
    return {"checkpoints_independently_recomputed": len(independent),
            "maximum_independent_bound": max(row[field] for row in independent.values()),
            "maximum_optimizer_bound": max(row[field] for row in optimizer_cert.values()),
            "maximum_absolute_gap_bound_disagreement": max(abs(row[field] - independent[key][field])
                                                            for key, row in optimizer_cert.items()),
            "maximum_newton_updates": max(row["newton_updates"] for row in optimizer_cert.values()),
            "maximum_backtracking_halvings": max(row["backtracking_halvings"] for row in optimizer_cert.values()),
            "certificate_threshold": CERTIFICATE_MAX}


def dev_select(parameterization, reference, dev_root, fit_sha, target):
    latent, states, optimizer, independent = authenticate_fits(parameterization, reference, dev_root, fit_sha, "dev-fit",
                                                              DEV_SEEDS, roster(None), None)
    probe = parameterization.DirectMatrix(reference.DIM).double()
    by_fit, pins = {}, {}
    totals = dict.fromkeys(map(ridge_code, RIDGES), 0)
    for seed in DEV_SEEDS:
        panel = reference.make_panel(seed, f"{STUDY}:dev-select:source", reference.SHIFTED_LENGTHS,
                                     reference.HELD_PER_LENGTH, latent, train=False)
        pins[str(seed)] = panel.digest()
        design = scoring_design(probe, panel)
        fit = {}
        for age in reference.AGES[:3]:
            fit[str(age)] = {str(n): {} for n in reference.SHIFTED_LENGTHS}
            for ridge in RIDGES:
                model = states[(seed, "convex_ridge", ridge, age)]
                strict = (read_margins(parameterization, reference, "convex_ridge", model, panel, design) > 0).all(dim=1)
                totals[ridge_code(ridge)] += int(strict.sum())
                for n in reference.SHIFTED_LENGTHS:
                    fit[str(age)][str(n)][ridge_code(ridge)] = int(strict[panel.length == n].sum())
        by_fit[str(seed)] = fit
    denominator = len(DEV_SEEDS) * 3 * len(reference.SHIFTED_LENGTHS) * reference.HELD_PER_LENGTH
    return reference.write_json(target, {"study": STUDY, "phase": "dev-select", "protocol_sha256": PROTOCOL_SHA256,
        "implementation_sha256": code_sha(), "dev_fit_lock_sha256": fit_sha, "dev_seeds": list(DEV_SEEDS),
        "selected_ridge": choose_ridge(totals), "pooled_strict_ridge_counts": totals,
        "selection_denominator_per_penalty": denominator, "ages": list(reference.AGES[:3]),
        "lengths": list(reference.SHIFTED_LENGTHS), "strict_counts_by_fit_age_length": by_fit,
        "dev_panel_sha256": pins, "validated_certificates": auth_report(optimizer, independent)}, 0o600)


def open_selection(reference, path, pin):
    lock = json.loads(read_pinned(path, pin))
    require(lock["study"] == STUDY and lock["phase"] == "dev-select" and lock["protocol_sha256"] == PROTOCOL_SHA256
            and lock["implementation_sha256"] == code_sha() and lock["dev_seeds"] == list(DEV_SEEDS)
            and lock["ages"] == list(reference.AGES[:3]) and lock["lengths"] == list(reference.SHIFTED_LENGTHS),
            "Selection authority does not match the prospective dev phase")
    by_fit = lock["strict_counts_by_fit_age_length"]
    expected = len(DEV_SEEDS) * 3 * len(reference.SHIFTED_LENGTHS) * reference.HELD_PER_LENGTH
    totals = dict.fromkeys(map(ridge_code, RIDGES), 0)
    require(set(by_fit) == set(map(str, DEV_SEEDS)), "Missing or extra dev fit in selection")
    for ages in by_fit.values():
        require(set(ages) == set(map(str, reference.AGES[:3])), "Missing or extra dev exposure in selection")
        for lengths in ages.values():
            require(set(lengths) == set(map(str, reference.SHIFTED_LENGTHS)), "Missing or extra dev length in selection")
            for counts in lengths.values():
                require(set(counts) == set(totals), "Missing or extra dev penalty in selection")
                for penalty, count in counts.items():
                    require(type(count) is int and 0 <= count <= reference.HELD_PER_LENGTH, "Invalid dev strict count")
                    totals[penalty] += count
    ridge = choose_ridge(totals)
    require(lock["pooled_strict_ridge_counts"] == totals and lock["selection_denominator_per_penalty"] == expected
            and lock["selected_ridge"] == ridge, "Selected ridge does not reconstruct from sealed exact counts")
    return ridge


def paired_intervals(diffs, gap, *, draws, groups):
    require(diffs.ndim == 4 and diffs.shape[:3] == gap.shape and diffs.shape[-1] == 4 and diffs.dtype == np.int8
            and draws > 0 and groups > 0 and np.all((diffs >= -1) & (diffs <= 1))
            and np.all((gap >= 0) & (gap < groups)), "Invalid paired whole-family contrast tape")
    compact = np.stack((diffs[..., :3].sum(axis=-1, dtype=np.int8), diffs[..., 3]), axis=-1)
    fits, lengths, families = gap.shape
    denom_by_fit = lengths * families * np.array([3, 1])
    denom = denom_by_fit * fits
    by_fit = compact.sum(axis=(1, 2)) / denom_by_fit
    estimate = compact.sum(axis=(0, 1, 2)) / denom
    cells = [rows[labels == index] for rows, labels in zip(compact.reshape(-1, families, 2),
                                                          gap.reshape(-1, families), strict=True) for index in range(groups)]
    require(all(len(rows) for rows in cells), "A registered fit-length-gap cell disappeared")
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    deviation = np.empty(draws)
    for start in range(0, draws, 256):
        stop = min(start + 256, draws)
        values = np.zeros((stop - start, 2), dtype=np.int64)
        for rows in cells:
            sampled = rng.integers(len(rows), size=(stop - start, len(rows)), dtype=np.int32)
            values += rows[sampled].sum(axis=1)
        deviation[start:stop] = np.abs(values / denom - estimate).max(axis=-1)
    return by_fit, estimate, float(np.quantile(deviation, .95, method="higher"))


def counts_and_loss(margins):
    strict = (margins > 0).all(dim=-1)
    ties = margins == 0
    logloss = torch.logaddexp(torch.zeros_like(margins), -margins)
    return {"families": len(strict), "layouts": margins.numel(), "strict_correct": int(strict.sum()),
            "families_with_any_tied_layout": int(ties.any(dim=-1).sum()), "tied_layouts": int(ties.sum()),
            "mean_logistic_loss": float(logloss.mean()), "mean_gold_oriented_margin": float(margins.mean())}


def pooled_summary(rows):
    total_families = sum(row["families"] for row in rows)
    total_layouts = sum(row["layouts"] for row in rows)
    strict = sum(row["strict_correct"] for row in rows)
    return {"families": total_families, "layouts": total_layouts, "strict_correct": strict,
            "strict_accuracy": strict / total_families,
            "families_with_any_tied_layout": sum(row["families_with_any_tied_layout"] for row in rows),
            "tied_layouts": sum(row["tied_layouts"] for row in rows),
            "mean_logistic_loss": math.fsum(row["layouts"] * row["mean_logistic_loss"] for row in rows) / total_layouts,
            "mean_gold_oriented_margin": math.fsum(row["layouts"] * row["mean_gold_oriented_margin"]
                                                   for row in rows) / total_layouts}


def held_role(parameterization, reference, fitted, latent, role, lengths, selected_ridge):
    arm_configs = roster(selected_ridge)
    probe = parameterization.DirectMatrix(reference.DIM).double()
    fit_results, role_pins, all_differences, all_gaps = {}, {}, [], []
    for seed in MAIN_SEEDS:
        panel = reference.make_panel(seed, f"{STUDY}:main-held:{role}", lengths, reference.HELD_PER_LENGTH, latent, train=False)
        require(tuple(panel.length.unique(sorted=True).tolist()) == lengths
                and all(int((panel.length == n).sum()) == reference.HELD_PER_LENGTH for n in lengths),
                "Held panel denominator changed")
        role_pins[str(seed)] = panel.digest()
        all_gaps.append(panel.gap_bin.numpy().reshape(len(lengths), reference.HELD_PER_LENGTH))
        design = scoring_design(probe, panel)
        fit, differences = {}, []
        for age in reference.AGES:
            margins = {arm: read_margins(parameterization, reference, arm, fitted[(seed, arm, setting, age)], panel, design)
                       for arm, setting in arm_configs}
            strict = {arm: (values > 0).all(dim=-1).to(torch.int8) for arm, values in margins.items()}
            differences.append((strict["convex_ridge"] - strict["full_adamw"]).numpy())
            subsets = {"pooled": torch.ones(len(panel.target), dtype=torch.bool),
                       **{str(n): panel.length == n for n in lengths}}
            fit[str(age)] = {label: {arm: counts_and_loss(values[rows]) for arm, values in margins.items()}
                             for label, rows in subsets.items()}
        fit_results[str(seed)] = fit
        all_differences.append(np.stack(differences, axis=-1).reshape(len(lengths), reference.HELD_PER_LENGTH, len(reference.AGES)))
    pooled = {str(age): {str(length): {arm: pooled_summary([fit[str(age)][str(length)][arm] for fit in fit_results.values()])
                                      for arm in ARMS} for length in ("pooled", *lengths)} for age in reference.AGES}
    return {"lengths": list(lengths), "families_per_fit_and_length": reference.HELD_PER_LENGTH,
            "independent_source_sha256": role_pins, "counts_and_loss_by_fit_age_length": fit_results,
            "pooled_by_age_length": pooled}, np.stack(all_differences), np.stack(all_gaps)


def score_held(parameterization, reference, main_root, fit_sha, selection_path, selection_sha, output):
    ridge = open_selection(reference, selection_path, selection_sha)
    latent, fitted, fit_cert, checked_cert = authenticate_fits(parameterization, reference, main_root, fit_sha,
                                                               "main-fit", MAIN_SEEDS, roster(ridge), selection_sha)
    seen, _, _ = held_role(parameterization, reference, fitted, latent, "seen", reference.TRAIN_LENGTHS, ridge)
    unseen, differences, gap = held_role(parameterization, reference, fitted, latent, "unseen", reference.SHIFTED_LENGTHS, ridge)
    by_fit, effect, radius = paired_intervals(differences, gap, draws=RESAMPLES, groups=len(reference.GAP_BINS))
    primary = {}
    for index, endpoint in enumerate(("early_equal_age_mean", "terminal")):
        value = float(effect[index])
        interval = (value - radius, value + radius)
        primary[endpoint] = {"convex_minus_full_adamw": value, "simultaneous_95_interval": list(interval),
                             "by_fit": dict(zip(map(str, MAIN_SEEDS), by_fit[:, index].tolist(), strict=True)),
                             "passes_ni": interval[0] > NI_FLOOR}
    primary["both_budgets_noninferior"] = all(result["passes_ni"] for result in primary.values())
    return reference.write_json(output, {"study": STUDY, "phase": "held-aggregate", "protocol_sha256": PROTOCOL_SHA256,
        "implementation_sha256": code_sha(), "parameterization_sha256": PARAMETERIZATION_SHA256,
        "reference_sha256": parameterization.RUNNER_SHA256, "old_selection_sha256": OLD_SELECTION_SHA256,
        "ridge_selection_sha256": selection_sha, "main_fit_lock_sha256": fit_sha, "fits": list(MAIN_SEEDS),
        "ages": list(reference.AGES), "adamw_rate": ADAM_RATE, "ridge_penalty": ridge,
        "trainable_parameter_counts": {"full_adamw": 270, "direct_adamw": 16, "convex_ridge": 16},
        "seen": seen, "unseen": unseen, "unseen_primary": primary, "held_loss_unit": "mean logistic loss over both equally weighted relabeling margins per family, original stock included",
        "validated_certificates": auth_report(fit_cert, checked_cert), "bootstrap": {
            "resamples": RESAMPLES, "pcg64_seed": BOOTSTRAP_SEED, "noninferiority_floor": NI_FLOOR,
            "simultaneous_radius": radius, "method": "95th percentile of the maximum absolute paired deviation over early and terminal contrasts",
            "resampling_unit": "whole families inside fixed fit, length, and gap; arms and ages tied within a draw"},
        "scope": "generated stock-assisted pair accuracy at matched label budgets with distinct regularization and compute"}, 0o644)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev-fit", "dev-select", "main-fit", "held"))
    parser.add_argument("--parameterization-runner", type=Path, required=True)
    parser.add_argument("--reference-runner", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--prior-selection", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--fit-lock-sha256")
    parser.add_argument("--ridge-selection", type=Path)
    parser.add_argument("--ridge-selection-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    read_pinned(args.protocol, PROTOCOL_SHA256)
    check_prior_rate(args.prior_selection)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parameterization = parameterization_runner(args.parameterization_runner)
    reference = parameterization.parent_runner(args.reference_runner)
    if args.phase == "dev-fit":
        require(not any((args.fit_lock_sha256, args.ridge_selection, args.ridge_selection_sha256, args.output)), "Unexpected dev-fit flags")
        print(fit_stage(parameterization, reference, args.checkpoints, "dev-fit", DEV_SEEDS, roster(None), None))
    elif args.phase == "dev-select":
        require(args.fit_lock_sha256 and args.output and not args.output.exists()
                and not any((args.ridge_selection, args.ridge_selection_sha256)), "Dev selection needs its authenticated fit and fresh output")
        print(dev_select(parameterization, reference, args.checkpoints, args.fit_lock_sha256, args.output))
    elif args.phase == "main-fit":
        require(args.ridge_selection and args.ridge_selection_sha256 and not any((args.output, args.fit_lock_sha256)),
                "Main fit needs its authenticated dev ridge choice")
        ridge = open_selection(reference, args.ridge_selection, args.ridge_selection_sha256)
        print(fit_stage(parameterization, reference, args.checkpoints, "main-fit", MAIN_SEEDS, roster(ridge), args.ridge_selection_sha256))
    else:
        require(args.ridge_selection and args.ridge_selection_sha256 and args.fit_lock_sha256 and args.output and not args.output.exists(),
                "Held scoring needs the ridge choice, main fit lock and fresh output")
        print(score_held(parameterization, reference, args.checkpoints, args.fit_lock_sha256, args.ridge_selection,
                         args.ridge_selection_sha256, args.output))


if __name__ == "__main__":
    main()
