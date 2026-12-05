"""An exact probability under an empirical, past-only forecast distribution."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from data import read
from reference import card, interval, load, logloss


def residuals(train, labels):
    qs, idx = np.unique(train["q"], return_index=True)
    return np.array([labels[k][2] for k in qs]) / 4. - train["common"][idx, 1]


def probability(data, residual, blend, chance, strength):
    h = data["history"]
    q = data["quotes"][..., 1]
    m = data["common"][..., 1]
    n = h[..., 0].sum(2)
    bias = h[..., 2].sum(2) / (n + 2)
    scale = (h[..., 3].sum(2) + 2) / (n + 2)
    weights = 1 / (1 + strength * scale)
    pair = (weights * (q - strength * bias)).sum(1) / weights.sum(1)
    support = ((1 - blend) * m + blend * pair)[:, None] + residual
    cut = q.mean(1, keepdims=True)
    high = ((support > cut) + .5 * (support == cut)).mean(1)
    edge = data["side"][:, 0]
    win = np.where(edge > 0, high, 1 - high)
    p = (1 - chance) * win + .5 * chance
    return np.log(p / (1 - p))


def score(root, source, result):
    _, lab, _, _ = read(source)
    residual = [residuals(load(root, "train", i), lab) for i in range(4)]

    def gather(role):
        rows = [load(root, role, i) for i in range(4)]
        return rows, np.concatenate([d["labels"][:, 0] for d in rows]), np.concatenate([d["q"] for d in rows])

    def predict(rows, opt):
        return np.concatenate([probability(d, r, *opt) for d, r in zip(rows, residual, strict=True)])

    dev, target, q = gather("dev")
    chosen = {}
    for label, strengths in (("blind", (0.,)), ("provenance", (.25, .5, 1.))):
        grid = {}
        for blend in (.10, .35, .65, 1.):
            for chance in (.1, .25, .5):
                for strength in strengths:
                    opt = (blend, chance, strength)
                    grid[opt] = card(predict(dev, opt), target, q)
        best = min(grid, key=lambda x: grid[x]["nll"])
        chosen[label] = (best, grid[best])
    test, target, q = gather("test")
    selected = {key: predict(test, config) for key, (config, _) in chosen.items()}
    metric = {key: card(v, target, q) for key, v in selected.items()}
    delta = interval(logloss(selected["blind"], target) - logloss(selected["provenance"], target), q)
    result.write_text(json.dumps({"development_selection": chosen, "held": metric,
                                 "held_provenance_gain": delta}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("tapes", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    score(a.tapes, a.source, a.output)
