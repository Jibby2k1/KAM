"""Fit fixed-dose next-byte utility on historical development articles."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from guard import prepare, proposal, repair, verify_vote
from held import snapshot
from native_tape import sha, write
from signed import SEEDS, read
from verifier import MODES, STRENGTH, load

RIDGE = .005
FLOOR = .15


def design(data, w, g, q, width, use):
    mask = data["far"] & (w > 0)
    gold = data["gold"] & mask
    far_w = np.where(mask, w, 0.)
    dose = far_w.sum(1)
    fixed = proposal(data, w, g, q) - q * g * (w * gold).sum(1)
    active = use & gold.any(1) & (mask & ~gold).any(1) & (q * g * dose > 0)
    assert np.all(fixed[active] > 0)
    features = data["verify"][active, :, :width].astype(float)
    log_w = np.log(np.maximum(far_w[active], 1e-300))
    log_w[~mask[active]] = -np.inf
    target_share = gold[active].astype(float)
    return features, log_w, target_share, fixed[active], (q * g * dose)[active], int(use.sum())


def objective(coef, features, log_w, gold, fixed, dose, count):
    logits = log_w + features @ coef
    vote = np.exp(logits - logits.max(1, keepdims=True))
    vote /= vote.sum(1, keepdims=True)
    target_share = (vote * gold).sum(1)
    prob = fixed + dose * target_share
    grad = (dose / prob)[:, None] * vote * (target_share[:, None] - gold)
    mean_nll = -np.log(prob).sum() / count
    deriv = np.einsum("ij,ijk->k", grad, features) / count
    return mean_nll + .5 * RIDGE * (coef @ coef), deriv + RIDGE * coef


def fit(record, prior, out, seed):
    oracle = out / "oracle.json"
    assert read(oracle)["advance"]
    features = record / "features"
    recorded = read(record / "run" / "SEAL.json")
    previous = prior / "run" / "SEAL.json"
    assert recorded["prior"] == sha(previous)
    assert recorded["features"]["dev"] == sha(features / "dev-features.json")
    models = read(previous)
    old, free = [snapshot(prior, models, seed, arm) for arm in ("preserve", "free")]
    train = load(features, "dev", "fit-0")
    cal = load(features, "dev", "cal-0")
    docs = np.unique(train["docs"])
    assert len(docs) == 40 and len(np.unique(cal["docs"])) == 20
    assert not np.intersect1d(docs, np.unique(cal["docs"])).size
    selected = np.random.default_rng(seed).choice(docs, 32, replace=False)
    use = np.isin(train["docs"], selected)
    train_parameters = prepare(train, old, free)
    cw, cg, cq = prepare(cal, old, free)
    models = {}
    for name, width in zip(MODES, (4, 6), strict=True):
        dx = design(train, *train_parameters, width, use)
        zero = np.zeros(width)
        baseline = objective(zero, *dx)[0]
        trace = [baseline]

        def checkpoint(coef):
            trace.append(float(objective(coef, *dx)[0]))

        opt = minimize(objective, zero, args=dx, method="L-BFGS-B", jac=True,
                       callback=checkpoint, options=dict(maxiter=80, ftol=1e-13, gtol=1e-9))
        assert opt.success or np.linalg.norm(opt.jac, ord=np.inf) < 1e-7, opt.message
        assert opt.fun <= baseline + 1e-12
        coef = opt.x
        rows = []
        for strength in STRENGTH:
            candidate = verify_vote(cal, cw, coef, strength)
            p = repair(cal, candidate, cg, cq, FLOOR)
            rows.append({k: float(-np.log(p[k]).mean()) for k in ("raw", "repair")})
        best = min(range(len(STRENGTH)), key=lambda k: (rows[k]["repair"], k))
        models[name] = dict(coefficients=coef.tolist(), trace=trace, iterations=opt.nit,
                            gradient_max=float(np.abs(opt.jac).max()),
                            selected=STRENGTH[best], calibration=rows, active_targets=len(dx[0]))
    write(out / f"utility-{seed}.json", dict(
        controllers=models, seed=seed, fit_targets=int(use.sum()),
        fit_docs=sorted(selected.tolist()), calibration_docs=sorted(np.unique(cal["docs"]).tolist()),
        features=recorded["features"]["dev"], prior=sha(previous), oracle=sha(oracle)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("record", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    fit(args.record, args.prior, args.output, args.seed)
