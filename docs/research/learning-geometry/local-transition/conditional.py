"""Conditional logit centering for multiclass forecasts. NumPy only.

fit uses labeled calibration people. predict_log_proba requires only the
latest symbol and the original logits. A row is one forecast, not a person.
"""
from dataclasses import dataclass

import numpy as np


def _logsoftmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def _check(latest, logits, classes):
    x, z = np.asarray(latest), np.asarray(logits, dtype=np.float64)
    if x.ndim != 1 or z.shape != (len(x), classes) or not len(x):
        raise ValueError("Expected a nonempty vector and one score row per observation")
    if not (np.issubdtype(x.dtype, np.integer) and x.min() >= 0 and x.max() < classes):
        raise ValueError("Expected class indices from zero through classes - 1")
    if not np.isfinite(z).all():
        raise ValueError("Expected finite logits")
    return x, z


def _tables(x, z, y):
    classes = z.shape[1]
    count = np.full((classes, classes), 0.5)
    np.add.at(count, (x, y), 1)
    log_base = np.log(count / count.sum(axis=1, keepdims=True))
    mean = np.stack([z[x == i].mean(axis=0) if np.any(x == i) else z.mean(axis=0)
                     for i in range(classes)])
    return log_base, mean


@dataclass(frozen=True)
class ConditionalForecast:
    log_base: np.ndarray
    mean: np.ndarray
    scale: float

    def predict_log_proba(self, latest, logits):
        x, z = _check(latest, logits, len(self.mean))
        return _logsoftmax(self.log_base[x] + self.scale * (z - self.mean[x]))


def fit(latest, logits, targets, people):
    """Leave one calibration person out per fold to choose a scalar in [0,4]."""
    x, z = _check(latest, logits, np.asarray(logits).shape[-1])
    y, _ = _check(targets, logits, z.shape[1])
    people = np.asarray(people)
    if people.shape != x.shape or len(np.unique(people)) < 2:
        raise ValueError("Expected at least two calibration people")
    if np.any(people != people):
        raise ValueError("Missing person ID")
    base = np.empty_like(z)
    resid = np.empty_like(z)
    weights = np.empty(len(x))
    for person in np.unique(people):
        valid = people == person
        b, m = _tables(x[~valid], z[~valid], y[~valid])
        base[valid] = b[x[valid]]
        resid[valid] = z[valid] - m[x[valid]]
        weights[valid] = 1.0 / valid.sum()

    def derivative(scale):
        p = np.exp(_logsoftmax(base + scale * resid))
        return weights @ ((p * resid).sum(axis=1) - resid[np.arange(len(x)), y])

    lo, hi = 0.0, 4.0
    if derivative(lo) >= 0:
        scale = lo
    elif derivative(hi) <= 0:
        scale = hi
    else:
        for _ in range(35):
            mid = (lo + hi) / 2
            if derivative(mid) > 0:
                hi = mid
            else:
                lo = mid
        scale = (lo + hi) / 2
    return ConditionalForecast(*_tables(x, z, y), scale)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    c = np.tile(np.arange(5), 80)
    z = rng.normal(size=(len(c), 5))
    y = (z + rng.normal(size=z.shape)).argmax(axis=1)
    ids = np.repeat(np.arange(4), 100)
    predictor = fit(c, z, y, ids)
    shifted = z + rng.normal(size=(5, 5))[c]
    other = fit(c, shifted, y, ids)
    result = predictor.predict_log_proba(c, z)
    np.testing.assert_allclose(result, other.predict_log_proba(c, shifted), atol=1e-9)
    np.testing.assert_allclose(np.exp(result).sum(axis=1), 1.0, atol=1e-12)
    for symbol in range(5):
        delta = result[c == symbol].mean(axis=0) - predictor.log_base[symbol]
        np.testing.assert_allclose(delta, delta.mean(), atol=1e-10)
    print("Probability, offset and mean log-odds checks passed.")
