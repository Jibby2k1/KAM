"""Deliberately small, calibrated track choice references and provenance interventions."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from pack import GROUPS

PENALTIES = (.001, .01, .1, 1.)
SCALES = (.25, .5, .75, 1., 1.5, 2.)


def load(root, role, fold):
    with np.load(root / f"{role}-{fold}.npz", allow_pickle=False) as archive:
        return dict(archive)


def weights(storm):
    _, ix, count = np.unique(storm, return_inverse=True, return_counts=True)
    w = 1. / count[ix]
    return w / w.sum()


def loss(z, y):
    return np.logaddexp(0., z) - z * y


def prob(z):
    return np.exp(-np.logaddexp(0., -z))


def card(z, y, storm):
    p = prob(z)
    w = weights(storm)
    return {"nll": float(w @ loss(z, y)),
            "brier": float(w @ ((p - y) ** 2)),
            "accuracy": float(w @ np.where(z > 0, y, np.where(z < 0, 1 - y, .5)))}


def interval(delta, storm):
    unique = np.unique(storm)
    values = np.asarray([delta[storm == s].mean() for s in unique], dtype=float)
    basins = np.asarray([s[:2] for s in unique])
    rng = np.random.default_rng(339817)
    draws = np.zeros(20000)
    for basin in np.unique(basins):
        v = values[basins == basin]
        draws += v[rng.integers(len(v), size=(len(draws),len(v)))].sum(1)
    return {"gain": float(values.mean()), "storm_95": (np.quantile(draws / len(values), [.025, .975])).tolist(),
            "by_storm": dict(zip(unique.tolist(), values.tolist(), strict=True))}


def audit_stats(data):
    h = data["history"].astype(float)
    available = h[..., 0]
    discounts = np.linspace(.45, 1., available.shape[-1])
    count = available @ discounts
    return available, (h[..., 1:] * discounts[:, None]).sum(2) / (count[..., None] + 2.)


def features(data, use_audit):
    q = data["quotes"].astype(float)
    motion = data["common"][:, :2].astype(float)
    axis = q[:,0,2:4] - q[:,1,2:4]
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    diff = q[:, 0] - q[:, 1]
    available, audit = audit_stats(data)
    available = available.mean(2)
    x = np.column_stack((diff, (axis * motion).sum(1), axis,
                         axis * data["common"][:, 2:3],
                         (axis * q[:, :, 2:4].mean(1)).sum(1), np.diff(available, axis=1)))
    if not use_audit:
        return x
    past = audit[:,0] - audit[:,1]
    signed = data["signed"]
    adjust = signed[:,0:1] * audit[:,0] - signed[:,1:2] * audit[:,1]
    projected = (axis * audit[:,:,:2].mean(1)).sum(1)
    return np.column_stack((x, past, adjust, projected))


def fit(data, reg, audit):
    X = features(data, audit)
    y = data["labels"]
    w = weights(data["storm"])
    scale = np.maximum(np.sqrt(w @ (X * X)), .03)
    x = X / scale
    coefficient = np.zeros(x.shape[1])
    for _ in range(32):
        p = prob(x @ coefficient)
        g = x.T @ (w * (p-y)) + reg * coefficient
        H = x.T @ ((w * p * (1.-p))[:,None] * x) + reg * np.eye(len(coefficient))
        change = np.linalg.solve(H, g)
        coefficient -= change
        if np.max(np.abs(change)) < 1e-10:
            break
    assert np.linalg.norm(g) < 1e-7
    return coefficient / scale


def blend(data, strength):
    h = data["history"]
    n = h[...,0].sum(2)
    avg = (h[...,3].sum(2) + 2.) / (n + 2.)
    return strength * (np.log(avg[:,1]) - np.log(avg[:,0]))


def swapped(data):
    x = dict(data)
    h = data["history"].copy()
    eligible = (h[:,0,:,0] == h[:,1,:,0]).all(1) & h[:,0,:,0].any(1)
    h[eligible] = h[eligible,::-1]
    x["history"] = h
    return x, eligible


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def tune(tapes, output):
    train = [load(tapes, "train", i) for i in range(len(GROUPS))]
    dev = [load(tapes, "dev", i) for i in range(len(GROUPS))]
    y = np.concatenate([r["labels"] for r in dev])
    s = np.concatenate([r["storm"] for r in dev])
    models = {}
    for mode in ("blind", "audit"):
        audit = mode == "audit"
        grid = []
        for reg in PENALTIES:
            coefs = [fit(t, reg, audit) for t in train]
            raw = np.concatenate([features(d,audit) @ c for d,c in zip(dev,coefs,strict=True)])
            for temp in SCALES:
                grid.append((card(raw*temp,y,s)["nll"], reg, temp, [c.tolist() for c in coefs]))
        models[mode] = min(grid, key=lambda cell:cell[0])
    alternatives = [(card(np.concatenate([blend(d,b) for d in dev]),y,s)["nll"], b)
                    for b in (0., .25, .5, .75, 1., 1.5, 2.)]
    models["simple_weight"] = min(alternatives)
    write(output, models)


def test(tapes, seal, output):
    models = json.loads(seal.read_bytes())
    pieces = []
    for group in range(len(GROUPS)):
        d = load(tapes, "test", group)
        matched, eligible = swapped(d)
        out = dict(labels=d["labels"], storm=d["storm"], matched=eligible,
                   fold=np.full(len(eligible),group), simple_weight=blend(d, models["simple_weight"][1]))
        for mode in ("blind", "audit"):
            _, _, scale, coefs = models[mode]
            use = mode == "audit"
            c = np.asarray(coefs[1-group])
            out[mode] = (features(d,use) @ c) * scale
            if use:
                out["swap"] = (features(matched,use) @ c) * scale
        pieces.append(out)
    p = {k: np.concatenate([v[k] for v in pieces]) for k in pieces[0]}
    y, storm, eligible = (p[k] for k in ("labels","storm","matched"))
    both = {"all": np.ones(len(y),bool), "al": np.char.startswith(storm,"al"),
            "ep": np.char.startswith(storm,"ep"), **{f"fold_{i}": p["fold"] == i for i in range(len(GROUPS))}}
    report = {}
    for key, use in both.items():
        yy, ss = y[use], storm[use]
        full = use & eligible
        report[key] = {"rows": int(use.sum()), "storms": len(set(ss)), "matched": int(full.sum()),
                       "matched_storms": len(set(storm[full])),
                       "scores": {m: card(p[m][use], yy, ss) for m in ("blind","audit","simple_weight")},
                       "audit_gain": interval((loss(p["blind"], y)-loss(p["audit"], y))[use], ss),
                       "swap_cost": interval((loss(p["swap"], y)-loss(p["audit"], y))[full], storm[full]),
                       "swap_probability_mean_abs": float(weights(storm[full]) @ abs(prob(p["swap"])-prob(p["audit"]))[full])}
    point = report["all"]["audit_gain"]
    report["passed"] = point["gain"] >= .01 and point["storm_95"][0] > 0.
    write(output, report)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=("dev","test"))
    cli.add_argument("tapes",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--seal",type=Path)
    a=cli.parse_args()
    if a.role == "dev":
        tune(a.tapes,a.output)
    else:
        test(a.tapes,a.seal,a.output)
