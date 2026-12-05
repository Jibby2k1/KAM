"""Fit then separately score the source-held ECB source-history qualification."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from qualify import YEARS, available_history, in_role, intake

RIDGES = (0.001, 0.01, 0.1, 1.0)


def per_forecaster(row, centers, context, history, outcomes, decision):
    _, _, _, old, new = row
    old, new = float(old), float(new)
    change = new - old
    before, after = centers
    basic = np.array([new, old, change, abs(change), abs(new - after),
                      abs(old - before), change * np.sign(after - before)])
    geometry = np.concatenate([basic, basic * context[0], basic * context[1]])
    age = (decision - history[0][0]).days / 365.25 if history else 0.
    errors = np.array([float(value - outcomes[m][1]) for _, m, _, value in history])
    if len(errors):
        magnitude = np.abs(errors)
        rank_weight = 1 / np.arange(1., len(errors) + 1)
        summaries = [errors.mean(), magnitude.mean(), np.median(magnitude),
                     np.sqrt(np.mean(errors**2)), errors[0], magnitude[0],
                     np.average(magnitude, weights=rank_weight)]
    else:
        summaries = np.zeros(7)
    return np.r_[geometry, len(history), age], np.asarray(summaries)


def tape(data, fold, role):
    rounds, outcomes, records, revisions = data
    groups = defaultdict(list)
    for row in revisions:
        origin, month, source, _, _ = row
        if month.year in YEARS[role] and in_role(fold, role, source):
            groups[origin, month].append(row)

    x, swapped, eligible, y, months = [], [], [], [], []
    for (origin, month), rows in sorted(groups.items()):
        if len(rows) < 2:
            continue
        decision = rounds[origin][0]
        available = max(m for m, (reported, _) in outcomes.items() if reported < decision)
        point_matrix = np.array([row[3:] for row in rows], dtype=float)
        centers = np.median(point_matrix, axis=0)
        context = float(outcomes[available][1]), np.std(point_matrix[:, 1])
        roster, geometry, audit = [], [], []
        for row in rows:
            h = available_history(records, rounds, row[2], origin)
            roster.append(tuple(m for _, m, _, _ in h))
            g, a = per_forecaster(row, centers, context, h, outcomes, decision)
            geometry.append(g)
            audit.append(a)
        target = outcomes[month][1]
        for a, b in combinations(range(len(rows)), 2):
            d1, d2 = abs(rows[a][4] - target), abs(rows[b][4] - target)
            y.append(1. if d1 < d2 else .5 if d1 == d2 else 0.)
            months.append(month.year * 100 + month.month)
            g = geometry[a] - geometry[b]
            h = audit[a] - audit[b]
            x.append(np.r_[g, h])
            swapped.append(np.r_[g, -h])
            eligible.append(len(roster[a]) >= 2 and roster[a] == roster[b])
    return np.asarray(x), np.asarray(swapped), np.asarray(eligible), np.asarray(y), np.asarray(months)


def probability(z):
    return np.exp(-np.logaddexp(0., -z))


def logloss(z, y):
    return np.logaddexp(0., z) - z * y


def weights(months):
    _, index, counts = np.unique(months, return_inverse=True, return_counts=True)
    return 1. / (len(counts) * counts[index])


def fit(x, y, w, ridge):
    scale = np.maximum(np.sqrt(w @ (x*x)), 0.001)
    f = x / scale
    beta = np.zeros(f.shape[1])
    diag = np.eye(len(beta)) * ridge
    for _ in range(40):
        z = f @ beta
        p = probability(z)
        grad = f.T @ ((p - y) * w) + ridge * beta
        if np.linalg.norm(grad, np.inf) < 1e-11:
            return beta / scale
        hess = f.T @ ((w*p*(1-p))[:, None] * f) + diag
        step = np.linalg.solve(hess, grad)
        first = w @ logloss(z, y) + ridge * (beta @ beta) / 2.
        sz = 1.
        while sz > 1e-6:
            cand = beta - sz * step
            score = w @ logloss(f @ cand, y) + ridge * (cand @ cand) / 2.
            if score <= first + 1e-15:
                beta = cand
                break
            sz /= 2.
        else:
            raise RuntimeError("Newton line search failed")
    raise RuntimeError("Newton fit failed to converge")


def train(data):
    fits = []
    for fold in range(4):
        xt, _, _, yt, mt = tape(data, fold, "train")
        xd, _, _, yd, md = tape(data, fold, "dev")
        wt, wd = weights(mt), weights(md)
        result = {}
        for model, end in [("geometry", -7), ("full", None)]:
            candidates = [(float(wd @ logloss(xd[:, :end] @ coef, yd)), r, coef)
                          for r in RIDGES for coef in [fit(xt[:, :end], yt, wt, r)]]
            loss, ridge, coef = min(candidates, key=lambda row: (row[0], -row[1]))
            result[model] = dict(ridge=ridge, dev_loss=loss, coefficients=coef.tolist(),
                                 grid=[list(row[:2]) for row in candidates])
        fits.append(result)
    return fits


def effect(values, months):
    unique = np.unique(months)
    by_month = np.array([values[months == m].mean() for m in unique])
    years = unique // 100
    seen = np.unique(years)
    blocks = [by_month[years == year] for year in seen]
    leave_out = {str(year): float(by_month[years != year].mean()) for year in seen}
    estimate = dict(gain=float(by_month.mean()), pairs=len(months), months=len(unique), leave_year_out=leave_out)
    if len(seen) == 5:
        totals, counts = np.array([b.sum() for b in blocks]), np.array([len(b) for b in blocks])
        resample = np.array(list(product(range(5), repeat=5)))
        estimates = totals[resample].sum(1) / counts[resample].sum(1)
        estimate["year_block_95"] = np.quantile(estimates, [.025, .975]).tolist()
    return estimate


def held(data, fits):
    spool = defaultdict(list)
    for fold, fit_config in enumerate(fits):
        x, swap, eligible, y, month = tape(data, fold, "test")
        geom = x[:, :-7] @ np.asarray(fit_config["geometry"]["coefficients"])
        coef = np.asarray(fit_config["full"]["coefficients"])
        full = x @ coef
        np.testing.assert_array_equal(-x @ coef, -full)
        exch = swap[eligible] @ coef
        spool["month"].append(month)
        spool["exchange_month"].append(month[eligible])
        spool["exchange_delta"].append(logloss(exch, y[eligible]) - logloss(full[eligible], y[eligible]))
        spool["exchange_move"].append(np.abs(probability(exch) - probability(full[eligible])))
        for name, z in [("constant", np.zeros_like(full)), ("geometry", geom), ("full", full)]:
            p = probability(z)
            spool[name + "_nll"].append(logloss(z, y))
            spool[name + "_brier"].append(y*(1-p)**2+(1-y)*p**2)
            spool[name + "_acc"].append(np.where(z>0, y, np.where(z<0, 1-y, .5)))
    cols = {name: np.concatenate(items) for name, items in spool.items()}
    w = weights(cols["month"])
    scores = {key: float(cols[key] @ w) for key in cols if key.endswith(("_nll", "_brier", "_acc"))}
    delta = effect(cols["geometry_nll"] - cols["full_nll"], cols["month"])
    exchange = effect(cols["exchange_delta"], cols["exchange_month"])
    exchange["mean_probability_move"] = float(cols["exchange_move"] @ weights(cols["exchange_month"]))
    passed = (delta["gain"] >= .01 and delta["year_block_95"][0] > 0
              and exchange["gain"] >= .005 and exchange.get("year_block_95", [0])[0] > 0)
    return dict(scores=scores, gain=delta, exchange=exchange, pass_gate=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "held"))
    parser.add_argument("root", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    inputs = ("microdata.zip", "hicp-rtd.csv")
    pins = {name: sha256((args.root / name).read_bytes()).hexdigest() for name in inputs}
    script_pins = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                   for name in ("qualify.py", "reference.py", "REFERENCE.md")}
    if args.mode == "fit":
        data = dict(inputs=pins, scripts=script_pins, fits=train(intake(args.root)))
        target = args.receipt
    else:
        learned = json.loads(args.receipt.read_text())
        assert (learned["inputs"], learned["scripts"]) == (pins, script_pins)
        data = held(intake(args.root), learned["fits"])
        data["selection_hash"] = sha256(args.receipt.read_bytes()).hexdigest()
        target = args.output
    with target.open("x") as f:
        f.write(json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n")
