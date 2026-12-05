"""Fit the matched candidate heads, freeze them, and evaluate the held month."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

from panels import PANEL_NAMES, hits

SEEDS = (13, 37, 79)
WIDTH = 8


def scores(x, params, nonlinear, derivative=False):
    d = x.shape[-1]
    matrix = params[:d * WIDTH].reshape(d, WIDTH)
    out = params[d * WIDTH:]
    z = x @ matrix
    gate = expit(z) if nonlinear else np.ones_like(z)
    activations = z * gate
    slope = gate * (1 + z * (1 - gate)) if nonlinear else gate
    if derivative:
        return (slope * out) @ matrix.T
    return activations @ out, activations, slope, out


def standardize(split, center, scale):
    x = (split["x"].astype(np.float64) - center) / scale
    return np.concatenate([x, np.ones_like(x[..., :1])], axis=-1)


def masked(value, available):
    return np.where(available, value, -1e4)


def fit(x, y, mask, seed, nonlinear):
    d = x.shape[-1]
    init = np.random.default_rng(seed).normal(0, 0.12, (d + 1) * WIDTH)
    history = []

    def loss(params):
        value, h, slope, out = scores(x, params, nonlinear)
        value = masked(value, mask)
        error = softmax(value, axis=1)
        error[np.arange(len(y)), y] -= 1
        error /= len(y)
        dh = error[..., None] * slope * out
        g = np.r_[(x.reshape(-1, d).T @ dh.reshape(-1, WIDTH)).ravel(),
                  np.einsum("ij,ijk->k", error, h)]
        penalty = 3e-4
        return (np.mean(logsumexp(value, axis=1) - value[np.arange(len(y)), y])
                + penalty * np.dot(params, params) / 2, g + penalty * params)

    def callback(params):
        history.append(float(loss(params)[0]))

    history.append(float(loss(init)[0]))
    result = minimize(loss, init, jac=True, method="L-BFGS-B", callback=callback,
                      options={"maxiter": 220, "ftol": 1e-10})
    return result.x, {"converged": bool(result.success), "iterations": int(result.nit),
                      "penalized_train_loss": history, "parameters": len(init)}


def evidence_choice(logits, mask):
    vals = masked(logits, mask)
    ordered = np.argsort(vals, axis=1, kind="stable")
    best, alt = ordered[:, -1], ordered[:, -2]
    row = np.arange(len(vals))
    margins = vals[row, best] - vals[row, alt]
    return best, margins


def threshold(selection, split):
    winner, margin = selection
    condition = split["meta"][:, 2]
    stress, unsupported = condition == 1, condition == 2
    correct = winner == split["y"]
    best = (0, None)
    for cutoff in sorted(set(margin[(winner != 2) & (stress | unsupported) & (margin > 0)]), reverse=True):
        accepted = (winner != 2) & (margin >= cutoff)
        n_bad = np.sum(accepted & stress & ~correct)
        n_unsupported = np.sum(accepted & unsupported)
        if 20 * n_bad <= stress.sum() and 20 * n_unsupported <= unsupported.sum():
            count = int(np.sum(accepted & stress))
            if count > best[0]:
                best = (count, float(cutoff))
    return best[1]


def fitted(logits, split, cutoff):
    winner, margins = evidence_choice(logits, split["available"])
    if cutoff is None:
        return np.full(len(winner), 2)
    return np.where((winner != 2) & (margins >= cutoff) & (margins > 0), winner, 2)


def fit_stage(root):
    train = np.load(root / "train.npz")
    dev = np.load(root / "dev.npz")
    flat = train["x"][train["available"]]
    center = flat.mean(axis=0, dtype=np.float64)
    scale = flat.std(axis=0, dtype=np.float64).clip(0.05)
    dev_x = standardize(dev, center, scale)
    x = standardize(train, center, scale)
    include = train["meta"][:, 2] != 3
    include &= train["available"][np.arange(len(x)), train["y"]]
    seal = {
        "center": center.tolist(), "scale": scale.tolist(), "scipy_version": scipy.__version__,
        "training_records": int(include.sum()), "encoder_source_sha256": {
            name: hashlib.sha256((root / f"{name}.npz").read_bytes()).hexdigest()
            for name in ("train", "dev")
        },
        "mini_lm_cutoff": threshold(evidence_choice(dev["raw"], dev["available"]), dev),
        "fits": {},
    }
    for arm in ("additive", "silu"):
        seal["fits"][arm] = {}
        for seed in SEEDS:
            params, receipts = fit(x[include], train["y"][include], train["available"][include],
                                   seed, arm == "silu")
            dev_scores = scores(dev_x, params, arm == "silu")[0]
            cutoff = threshold(evidence_choice(dev_scores, dev["available"]), dev)
            seal["fits"][arm][str(seed)] = {**receipts, "params": params.tolist(), "cutoff": cutoff}
    path = root / "fit-seal.json"
    path.write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")


def summarize(pred, split, native_hard):
    target = split["y"]
    prediction = pred.reshape(-1, 2, 4)
    gold = target.reshape(-1, 2, 4)
    result = {}
    for i, panel in enumerate(PANEL_NAMES):
        preds, answers = prediction[:, :, i], gold[:, :, i]
        ok = preds == answers
        nonnull = preds != 2
        record = {
            "correct": int(ok.sum()), "accepted": int(nonnull.sum()), "attempts": preds.size,
            "incorrect_certification": int((nonnull & ~ok).sum()),
            "both_correct": int(ok.all(axis=1).sum()),
            "pairs": len(ok), "incorrect_equality": int(((preds[:, 0] == preds[:, 1]) &
                                                        nonnull[:, 0]).sum()) if i != 2 else None,
        }
        if i == 0:
            record["natural_competing_pairs"] = int(native_hard.sum())
            record["natural_competing_both_correct"] = int(ok[native_hard].all(axis=1).sum())
            record["natural_competing_false_equality"] = int(((preds[:, 0] == preds[:, 1]) &
                                                  nonnull[:, 0] & native_hard).sum())
        result[panel] = record
    return result


def boot(articles, values):
    _, groups = np.unique(articles, return_inverse=True)
    count = np.bincount(groups)
    total = np.bincount(groups, weights=values)
    rng = np.random.default_rng(919212)
    samples = rng.integers(0, len(count), size=(4000, len(count)))
    estimates = total[samples].sum(axis=1) / count[samples].sum(axis=1)
    return {"mean": float(np.mean(values)), "ci95": np.quantile(estimates, [0.025, 0.975]).tolist()}


def gradient_geometry(x, available, params, nonlinear):
    gradients = scores(x, params, nonlinear, derivative=True)[..., :-1]
    gradients = gradients[:, :2][available[:, :2]]
    norms = np.linalg.norm(gradients, axis=1)
    mean = gradients.mean(axis=0)
    cosine = gradients @ mean / (norms * np.linalg.norm(mean) + 1e-12)
    layers = np.linalg.svd(gradients, compute_uv=False)
    mass = layers ** 2 / np.maximum(1e-12, np.sum(layers ** 2))
    return {"gradient_effective_rank": float(1 / np.sum(mass ** 2)),
            "mean_cosine_to_mean_gradient": float(np.mean(cosine)),
            "gradient_singular_mass": mass.tolist()}


def held(root, roster):
    seal_path = root / "fit-seal.json"
    seal = json.loads(seal_path.read_text())
    for name, digest in seal["encoder_source_sha256"].items():
        if hashlib.sha256((root / f"{name}.npz").read_bytes()).hexdigest() != digest:
            raise ValueError(f"calibration audit failed for {name}")
    test = np.load(root / "test.npz")
    rows = json.loads(roster.read_text())["test"]
    native_hard = np.array([bool(hits(row[4], row[3]) or hits(row[5], row[2])) for row in rows])
    x = standardize(test, seal["center"], seal["scale"])
    available = test["available"]
    unique = np.where(available[:, :2].sum(axis=1) == 1, np.argmax(available[:, :2], axis=1), 2)
    original = fitted(test["raw"], test, seal["mini_lm_cutoff"])
    result = {
        "seal_sha256": hashlib.sha256(seal_path.read_bytes()).hexdigest(),
        "encoder": {name: json.loads((root / f"{name}-encoding.json").read_text())
                    for name in ("train", "dev", "test")},
        "unique_literal": summarize(unique, test, native_hard),
        "raw_qa": summarize(original, test, native_hard),
        "raw_qa_cutoff": seal["mini_lm_cutoff"],
        "fits": {},
    }
    preds = {}
    for arm, fitted_runs in seal["fits"].items():
        result["fits"][arm] = {}
        for seed, run in fitted_runs.items():
            params = np.array(run["params"])
            logits = scores(x, params, arm == "silu")[0]
            chosen = fitted(logits, test, run["cutoff"])
            preds[arm, seed] = chosen
            stress = test["meta"][:, 2] == 1
            result["fits"][arm][seed] = {
                **{k: v for k, v in run.items() if k != "params"},
                "test": summarize(chosen, test, native_hard),
                "geometry": gradient_geometry(x[stress], available[stress], params, arm == "silu"),
            }
    gold = test["y"].reshape(-1, 2, 4)
    diffs = []
    for seed in map(str, SEEDS):
        def both(arm):
            choices = preds[arm, seed].reshape(-1, 2, 4)
            return (choices[:, :, 1] == gold[:, :, 1]).all(axis=1).astype(float)
        diffs.append(both("silu") - both("additive"))
    article = test["articles"]
    result["paired_silu_minus_additive"] = boot(article, np.mean(diffs, axis=0))
    result["seed_deltas"] = [float(np.mean(diff)) for diff in diffs]
    result["interventions"] = {}
    for arm in ("additive", "silu"):
        interventions = []
        for seed in map(str, SEEDS):
            pred = preds[arm, seed].reshape(-1, 2, 4)
            # Correct unsupported behavior is abstention. The intervention statistic
            # counts recovery of the original value under both deletion conditions.
            sham = (pred[:, :, 3] == gold[:, :, 3]).mean(axis=1)
            removed = (pred[:, :, 2] == gold[:, :, 3]).mean(axis=1)
            interventions.append(sham - removed)
        result["interventions"][arm] = boot(article, np.mean(interventions, axis=0))
    checked = result["paired_silu_minus_additive"]
    fit_results = result["fits"]
    safety = all(
        fit_results["silu"][seed]["test"]["stress"]["incorrect_equality"]
        <= fit_results["additive"][seed]["test"]["stress"]["incorrect_equality"]
        and 20 * fit_results["silu"][seed]["test"]["removed"]["accepted"]
        <= fit_results["silu"][seed]["test"]["removed"]["attempts"] for seed in map(str, SEEDS)
    )
    result["decision"] = "pass" if (
        checked["mean"] >= 0.05 and checked["ci95"][0] > 0
        and min(result["seed_deltas"]) > 0 and safety
    ) else "fail"
    (root / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "held"])
    p.add_argument("root", type=Path)
    p.add_argument("roster", type=Path)
    a = p.parse_args()
    if a.stage == "fit":
        if (a.root / "test.npz").exists():
            raise ValueError("fitting refused after held encoding")
        fit_stage(a.root)
    else:
        held(a.root, a.roster)
