"""Frozen probability endpoints and an inference-visible scalar read gate."""
import numpy as np
from scipy.special import expit

from guard import prepare, proposal, repair, verify_vote

FLOOR = .15
GRID = (0., .25, .5, .75, 1., 1.25, 1.5, 2.)
STATIC = tuple(np.linspace(0., 1., 17))
MODES = ("query", "source")
RIDGE = .003


def endpoints(data, old, free, controller):
    w, g, q = prepare(data, old, free)
    votes = []
    for mode in ("source", "query"):
        row = controller[mode]
        votes.append(verify_vote(data, w, np.asarray(row["coefficients"]), row["selected"]))
    utility, query_utility = votes
    return w, utility, g, q, query_utility


def features(data, weights, utility, query_utility, mode):
    far = data["far"]
    masked = weights * far
    dose = masked.sum(1)
    v = masked / np.maximum(dose[:, None], 1e-300)
    q, corroboration, depth, lag, hist, cross = np.moveaxis(data["verify"], -1, 0)
    delta = query_utility - weights

    def mean(x):
        return (x * v).sum(1)

    def std(x):
        center = mean(x)
        return np.sqrt(np.maximum(mean((x - center[:, None]) ** 2), 0.))

    change = (np.abs(delta) * far).sum(1)
    common = [dose, mean(q), mean(corroboration), mean(depth), mean(lag), std(q),
              change, (q * delta).sum(1)]
    if mode == "source":
        src = data["source_ok"]
        extra = [mean(src), mean(hist), std(hist), mean(cross), (hist * (utility - weights)).sum(1)]
    else:
        extra = [dose ** 2, mean(q) ** 2, mean(depth) ** 2, mean(q) * mean(corroboration),
                 change * mean(lag)]
    return np.column_stack(common + extra)


def apply(w, u, gate):
    return w + gate[:, None] * (u - w)


def nll_objective(theta, x, base, delta, n):
    z = expit(x @ theta)
    p = base + z * delta
    f = -np.log(p).sum() / n + .5 * RIDGE * np.dot(theta, theta)
    derivative = -(delta / p) * z * (1-z)
    grad = x.T @ derivative / n + RIDGE * theta
    return f, grad


def weight(data, prior, mode, saved):
    w, u, _, _, qu = prior
    x = features(data, w, u, qu, mode)
    x = (x - np.asarray(saved["center"])) / np.asarray(saved["scale"])
    x = np.column_stack((np.ones(len(x)), x))
    return expit(saved["strength"] * (x @ np.asarray(saved["theta"])))


def probabilities(data, prior, gate):
    w, u, g, q, _ = prior
    adjusted = apply(w, u, gate)
    np.testing.assert_allclose((adjusted*data["far"]).sum(1), (w*data["far"]).sum(1),
                               rtol=0, atol=3e-14)
    np.testing.assert_array_equal(adjusted[~data["far"]], w[~data["far"]])
    return repair(data, adjusted, g, q, FLOOR)
