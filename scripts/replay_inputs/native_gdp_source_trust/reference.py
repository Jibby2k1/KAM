"""Fit and score the operational natural-data reference using dated observations."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np


PENALTIES = (.0003, .003, .03, .3, 3.)


def load(root, role, fold):
    with np.load(root / f"{role}-{fold}.npz", allow_pickle=False) as archive:
        return dict(archive)


def logloss(logits, labels):
    return np.logaddexp(0., logits) - labels * logits


def sigmoid(logits):
    return np.exp(-np.logaddexp(0., -logits))


def group_weights(groups):
    _, ix, count = np.unique(groups, return_inverse=True, return_counts=True)
    weight = 1. / count[ix]
    return weight / weight.sum()


def exchange(data, matched=False):
    copied = dict(data)
    history = data["history"].copy()
    mask = history[:, :, :, 0]
    take = (mask[:, 0] == mask[:, 1]).all(1) & mask[:, 0].any(1) if matched else np.ones(len(history), bool)
    history[take] = history[take, ::-1]
    copied["history"] = history
    return copied, take


def features(data, provenance):
    q = data["quotes"].astype(float)
    h = data["history"].astype(float)
    signed = data["signed"].astype(float)
    orientation = data["side"][:, :1]
    support = signed[:, :1] - signed[:, 1:]
    early = q[:, :, 0].mean(1, keepdims=True)
    late = q[:, :, 1].mean(1, keepdims=True)
    separation = np.abs(q[:, 0, 3:4] - q[:, 1, 3:4])
    mean_rev = q[:, :, 2].mean(1, keepdims=True)
    gap = q[:, 0, :2] - q[:, 1, :2]
    participation = h[..., 0].sum(2) / h.shape[2]
    out = np.column_stack((orientation * np.column_stack((np.ones(len(q)), data["common"], early,
                                                           late, separation, mean_rev)), gap, support,
                           support * separation, np.diff(participation, axis=1),
                           orientation[:, 0] * participation.mean(1)))
    if not provenance:
        return out
    discount = np.linspace(.45, 1., h.shape[2])
    n = (h[..., 0] * discount).sum(2)
    means = (h[..., 1:] * discount[:, None]).sum(2) / (n[..., None] + 2.)
    dif = means[:, 0] - means[:, 1]
    support_weighted = signed[:, :1] * means[:, 0] - signed[:, 1:] * means[:, 1]
    source_error_bias = orientation * means[:, :, 1].mean(1, keepdims=True)
    return np.column_stack((out, dif, support_weighted, source_error_bias))


def fit(data, penalty, provenance):
    x = features(data, provenance)
    y = data["labels"][:, 0]
    w = group_weights(data["q"])
    scale = np.maximum(np.sqrt(w @ (x * x)), .025)
    f = x / scale
    slope = np.zeros(f.shape[1])
    for _ in range(40):
        z = f @ slope
        p = sigmoid(z)
        gradient = f.T @ (w * (p - y)) + penalty * slope
        hessian = f.T @ ((w * p * (1. - p))[:, None] * f) + penalty * np.eye(len(slope))
        step = np.linalg.solve(hessian, gradient)
        slope -= step
        if np.max(abs(step)) < 1e-10:
            break
    assert np.linalg.norm(gradient) < 1e-6
    return slope / scale


def card(logits, label, q):
    metric = {
        "nll": logloss(logits, label),
        "brier": (sigmoid(logits) - label) ** 2,
        "accuracy": np.where(logits > 0., label, np.where(logits < 0., 1. - label, .5)),
    }
    weight = group_weights(q)
    return {key: float(weight @ value) for key, value in metric.items()}


def interval(values, q):
    quarters = np.unique(q)
    sequence = np.array([values[q == t].mean() for t in quarters])
    random = np.random.default_rng(1979005)
    n = len(sequence)
    samples = sequence[random.integers(n, size=(20000, n))].mean(1)
    starts = random.integers(n, size=(20000, (n + 3) // 4, 1))
    indices = ((starts + np.arange(4)) % n).reshape(20000, -1)[:, :n]
    blocks = sequence[indices].mean(1)
    return {"nll_gain": float(sequence.mean()),
            "quarter_95": np.quantile(samples, [.025, .975]).tolist(),
            "four_quarter_block_95": np.quantile(blocks, [.025, .975]).tolist(),
            "quarters": n,
            "quarter_gain": {str(k): float(v) for k, v in zip(quarters, sequence, strict=True)}}


def qualification(root, out):
    train = [load(root, "train", side) for side in range(4)]
    dev = [load(root, "dev", side) for side in range(4)]
    q = np.concatenate([v["q"] for v in dev])
    target = np.concatenate([v["labels"][:, 0] for v in dev])
    choices = {}
    preds = {}
    for key, provenance in (("blind", False), ("provenance", True)):
        scored = {}
        for penalty in PENALTIES:
            weights = [fit(v, penalty, provenance) for v in train]
            z = np.concatenate([features(v, provenance) @ w for v, w in zip(dev, weights, strict=True)])
            scored[penalty] = (card(z, target, q), weights, z)
        selected = min(scored, key=lambda key: scored[key][0]["nll"])
        stats, weights, preds[key] = scored[selected]
        choices[key] = {"selected_penalty": selected, "weights": [w.tolist() for w in weights],
                        "development": stats, "grid": {str(k): v[0] for k, v in scored.items()}}
    gain = interval(logloss(preds["blind"], target) - logloss(preds["provenance"], target), q)
    record = {"references": choices, "development_provenance_gain": gain}
    out.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")


def held(root, seal, out):
    record = json.loads(seal.read_bytes())
    z = {}
    y = []
    groups = []
    kept = []
    for side in range(4):
        r = load(root, "test", side)
        y.append(r["labels"])
        groups.append(r["q"])
        matched, usable = exchange(r, matched=True)
        kept.append(usable)
        unpaired, _ = exchange(r)
        for key, provenance, data in (("blind", False, r), ("provenance", True, r),
                                       ("matched_swap", True, matched), ("all_swap", True, unpaired)):
            ref = "provenance" if provenance else "blind"
            weights = np.array(record["references"][ref]["weights"][side])
            z.setdefault(key, []).append(features(data, provenance) @ weights)
    logits = {key: np.concatenate(values) for key, values in z.items()}
    target, q, eligible = np.concatenate(y), np.concatenate(groups), np.concatenate(kept)
    summary = {key: card(v, target[:, 0], q) for key, v in logits.items()}
    losses = {key: logloss(v, target[:, 0]) for key, v in logits.items()}
    secondary = np.isfinite(target[:, 1])
    first = {key: card(v[secondary], target[secondary, 1], q[secondary])
             for key, v in logits.items() if key in {"blind", "provenance"}}
    result = {"third_release": summary, "first_release_secondary": first,
              "provenance_gain": interval(losses["blind"] - losses["provenance"], q),
              "matched_swap_loss": interval((losses["matched_swap"] - losses["provenance"])[eligible], q[eligible]),
              "all_swap_loss": interval(losses["all_swap"] - losses["provenance"], q),
              "rows": len(q), "match_eligible": int(eligible.sum())}
    out.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=["dev", "held"])
    cli.add_argument("tapes", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seal", type=Path)
    a = cli.parse_args()
    if a.role == "dev":
        qualification(a.tapes, a.output)
    else:
        held(a.tapes, a.seal, a.output)
