"""Prefix-measurable predictions for a Markov source with a possible reset."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np


@dataclass(frozen=True)
class SwitchingEpisodes:
    symbols: np.ndarray
    matrices: np.ndarray
    switch_step: np.ndarray

    def identities(self):
        return tuple(sha256(matrix.astype("<f8", copy=False).tobytes()).hexdigest() for matrix in self.matrices)

    def active_probabilities(self):
        rows = np.arange(len(self.symbols))[:, None]
        steps = np.arange(self.symbols.shape[1] - 1)
        regime = (self.switch_step[:, None] >= 0) & (steps >= self.switch_step[:, None])
        return self.matrices[rows, regime.astype(np.int64), self.symbols[:, :-1]]


def draw(seed, rows, width, states, concentration, switch_times, retained=.25):
    if not 0 < retained < 1 or not len(switch_times) or max(switch_times) >= width:
        raise ValueError("Expected internal switch steps and a nondegenerate retention rate")
    rng = np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence([576001, seed])))
    matrices = rng.dirichlet(np.full(states, concentration), size=(rows, 2, states))
    changes = rng.choice(switch_times, size=rows)
    changes[rng.random(rows) < retained] = -1
    symbols = np.empty((rows, width + 1), dtype=np.int64)
    symbols[:, 0] = rng.integers(states, size=rows)
    cdf = matrices.cumsum(axis=-1)
    cdf[..., -1] = 1.
    samples = rng.random((rows, width))
    row_ids = np.arange(rows)
    for step in range(width):
        mode = ((changes >= 0) & (step >= changes)).astype(np.int64)
        cutoff = cdf[row_ids, mode, symbols[:, step]]
        symbols[:, step + 1] = (samples[:, step, None] > cutoff).sum(axis=-1)
    return SwitchingEpisodes(symbols, matrices, changes)


def checked_prefix(prefix, states, concentration):
    a = np.asarray(prefix)
    if (a.ndim != 2 or min(a.shape) < 1 or not np.issubdtype(a.dtype, np.integer)
            or a.min() < 0 or a.max() >= states or not np.isfinite(concentration) or concentration <= 0):
        raise ValueError("Expected valid token prefixes and a positive finite prior")
    return a


def weighted_switch_predictive(prefix, states, concentration, switch_times, retained=.25):
    """Marginalize the switch instant before predicting each unseen successor."""
    prefix = checked_prefix(prefix, states, concentration)
    switches = tuple(switch_times)
    if not switches or tuple(sorted(set(switches))) != switches or switches[0] < 0 or not 0 < retained < 1:
        raise ValueError("Expected sorted unique nonnegative switch instants and a retention rate")
    batch, width = prefix.shape
    hypotheses = len(switches) + 1
    schedule = {t: j + 1 for j, t in enumerate(switches)}
    counts = np.full((batch, hypotheses, states, states), concentration)
    log_weight = np.broadcast_to(np.log([retained, *((1. - retained) / len(switches) for _ in switches)]),
                                 (batch, hypotheses)).copy()
    output = np.empty((batch, width, states))
    posterior_switch = np.empty((batch, width))
    rows = np.arange(batch)[:, None]
    columns = np.arange(hypotheses)[None, :]
    for t in range(width):
        if t in schedule:
            counts[:, schedule[t]] = concentration
        current = prefix[:, t, None]
        row = counts[rows, columns, current]
        conditional = row / row.sum(axis=-1, keepdims=True)
        unnormalized = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
        weight = unnormalized / unnormalized.sum(axis=1, keepdims=True)
        output[:, t] = np.einsum("bh,bhs->bs", weight, conditional)
        posterior_switch[:, t] = weight[:, 1:1 + np.searchsorted(switches, t, side="right")].sum(axis=1)
        if t + 1 < width:
            observed = prefix[:, t + 1, None]
            log_weight += np.log(conditional[rows, columns, observed])
            counts[rows, columns, current, observed] += 1
    return output, posterior_switch


def count_predictive(prefix, states, concentration, *, window=None, discount=1., known_switch=None):
    """Read a bounded, discounted, or known-reset count baseline."""
    prefix = checked_prefix(prefix, states, concentration)
    if (window is not None and (window < 1 or discount != 1. or known_switch is not None)) or not 0 < discount <= 1:
        raise ValueError("Use one finite window, exponential discount, or known reset")
    if known_switch is not None and (discount != 1. or np.shape(known_switch) != (len(prefix),)):
        raise ValueError("Expected exactly one oracle reset argument per episode")
    batch, width = prefix.shape
    counts = np.zeros((batch, states, states))
    output = np.empty((batch, width, states))
    index = np.arange(batch)
    for t in range(width):
        if t:
            counts *= discount
            counts[index, prefix[:, t - 1], prefix[:, t]] += 1.
            if window is not None and t > window:
                old = t - window
                counts[index, prefix[:, old - 1], prefix[:, old]] -= 1.
        if known_switch is not None:
            counts[known_switch == t] = 0.
        row = counts[index, prefix[:, t]] + concentration
        output[:, t] = row / row.sum(axis=1, keepdims=True)
    return output
