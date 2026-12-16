"""Reference implementation of count forecasts with centered neural residuals.

NumPy. Supply calibration histories of width >= 4, calibration targets,
frozen network logits and separate calibration-person IDs. The default uses
at most 16 symbols and histories of length 4 for the count table.
"""
from dataclasses import dataclass
import numpy as np

STRENGTHS = (2048, 512, 128, 32, 8)


def logsoftmax(z):
    t = z - z.max(axis=1, keepdims=True)
    return t - np.log(np.exp(t).sum(axis=1, keepdims=True))


def code(x, k, size):
    return x[:, -k:].astype(np.int64) @ (size ** np.arange(k - 1, -1, -1))


def _check(x, z, size):
    if x.ndim != 2 or len(x) == 0 or x.shape[1] < 4 or z.shape != (len(x), size):
        raise ValueError("Need at least four symbols per row and one logit per outcome")
    if not np.issubdtype(x.dtype, np.integer) or x.min() < 0 or x.max() >= size:
        raise ValueError("Invalid history index")
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite scores")


def _counts(x, y, size, depth):
    return [np.bincount(size * code(x, k, size) + y, minlength=size**(k+1))
            .reshape(-1, size) for k in range(1, depth+1)]


def _estimate(counts, alpha):
    size = counts[0].shape[1]
    table = counts[0] + 0.5
    table /= table.sum(axis=1, keepdims=True)
    for count in counts[1:]:
        table = (count + alpha * np.tile(table, (size, 1))) / (count.sum(axis=1, keepdims=True) + alpha)
    return np.log(table)


def _means(x, z, depth):
    size = z.shape[1]
    means = [z.mean(axis=0, keepdims=True)]
    for k in range(1, depth + 1):
        key = code(x, k, size)
        count = np.bincount(key, minlength=size**k)
        sums = np.zeros((len(count), size))
        np.add.at(sums, key, z)
        parent = np.tile(means[-1], (size, 1))
        present = count > 0
        parent[present] = sums[present] / count[present, None]
        means.append(parent)
    return means[-1]


def _choose(x, y, people, size):
    settings = [(1, 0)] + [(k, a) for k in (2, 3, 4) for a in STRENGTHS]
    losses = []
    for u in np.unique(people):
        valid = people == u
        counts = _counts(x[~valid], y[~valid], size, 4)
        losses.append([-_estimate(counts[:k], a)[code(x[valid], k, size), y[valid]].mean()
                       for k, a in settings])
    return settings[int(np.argmin(np.mean(losses, axis=0)))]


def _scale(b, r, y, w):
    def derivative(t):
        p = np.exp(logsoftmax(b + t * r))
        return w @ ((p * r).sum(axis=1) - r[np.arange(len(y)), y])
    l, h = 0., 4.
    if derivative(l) >= 0:
        return l
    if derivative(h) <= 0:
        return h
    for _ in range(35):
        mid = (l + h) / 2
        if derivative(mid) > 0:
            h = mid
        else:
            l = mid
    return (l + h) / 2


@dataclass(frozen=True)
class Forecast:
    depth: int
    strength: int
    center_depth: int
    scale: float
    table: np.ndarray
    means: np.ndarray

    def predict_log_proba(self, x, z):
        size = self.table.shape[1]
        _check(x, z, size)
        b = self.table[code(x, self.depth, size)]
        r = z.astype(float)
        if self.center_depth:
            r = r - self.means[code(x, self.center_depth, size)]
        return logsoftmax(b + self.scale * r)


def fit(x, z, y, people, *, center="one", setting=None):
    """Choose counts and a residual weight on calibration people only."""
    size = z.shape[1]
    if not 2 <= size <= 16:
        raise ValueError("This dense reference supports vocabularies of 2–16 symbols")
    _check(x, z, size)
    if y.shape != (len(x),) or not np.issubdtype(y.dtype, np.integer) or y.min() < 0 or y.max() >= size:
        raise ValueError("Invalid targets")
    if people.shape != y.shape or len(np.unique(people)) < 2 or np.any(people != people):
        raise ValueError("At least two calibration people required")
    z = z.astype(float)
    d, alpha = setting if setting is not None else _choose(x, y, people, size)
    if (d, alpha) != (1, 0) and (d not in (2, 3, 4) or alpha not in STRENGTHS):
        raise ValueError("Invalid smoothing setting")
    k = {"one": 1, "none": 0, "matched": d}[center]
    base, r = np.empty_like(z), z.copy()
    weights = np.empty(len(y))
    for u in np.unique(people):
        v = people == u
        sub = _estimate(_counts(x[~v], y[~v], size, d), alpha)
        base[v] = sub[code(x[v], d, size)]
        if k:
            r[v] -= _means(x[~v], z[~v], k)[code(x[v], k, size)]
        weights[v] = 1 / v.sum()
    scale = _scale(base, r, y, weights)
    return Forecast(d, alpha, k, scale, _estimate(_counts(x, y, size, d), alpha), _means(x, z, k))
