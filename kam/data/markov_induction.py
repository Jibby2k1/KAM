"""Independent Dirichlet–Markov episodes and prefix-measurable predictions."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from numpy.typing import NDArray

_SPLITS = {"train": 1, "validation": 2, "test": 3, "shifted-test": 4}
_NAMESPACE = 570314


@dataclass(frozen=True)
class MarkovEpisodes:
    symbols: NDArray[np.int64]
    transition: NDArray[np.float64]

    def matrix_ids(self) -> tuple[str, ...]:
        return tuple(sha256(q.astype("<f8", copy=False).tobytes()).hexdigest() for q in self.transition)


def episodes(*, split: str, seed: int, batch: int, rows: int, states: int, width: int,
             concentration: float) -> MarkovEpisodes:
    if split not in _SPLITS or min(seed, batch) < 0:
        raise ValueError("Unknown split or negative stream identifier")
    if rows < 1 or states < 2 or width < 1 or not np.isfinite(concentration) or concentration <= 0:
        raise ValueError("Invalid Dirichlet–Markov dimensions or prior")
    rng = np.random.Generator(np.random.PCG64DXSM(
        np.random.SeedSequence([_NAMESPACE, _SPLITS[split], seed, batch])))
    transition = rng.dirichlet(np.full(states, concentration), size=(rows, states))
    cdf = transition.cumsum(axis=-1)
    cdf[..., -1] = 1.
    symbols = np.empty((rows, width + 1), dtype=np.int64)
    symbols[:, 0] = rng.integers(states, size=rows)
    draws = rng.random((rows, width))
    index = np.arange(rows)
    for t in range(width):
        symbols[:, t+1] = (draws[:, t, None] > cdf[index, symbols[:, t]]).sum(axis=-1)
    return MarkovEpisodes(symbols, transition)


def posterior_predictive(prefix: NDArray[np.int64], alpha: NDArray[np.float64]) -> NDArray[np.float64]:
    """For every visible current symbol, predict its unseen successor."""
    priors = np.asarray(alpha, dtype=np.float64)
    tokens = np.asarray(prefix)
    if priors.ndim != 2 or priors.shape[0] != priors.shape[1] or not np.isfinite(priors).all() or np.any(priors <= 0):
        raise ValueError("The prior must be a finite positive square matrix")
    states = priors.shape[0]
    if (tokens.ndim != 2 or min(tokens.shape) < 1 or not np.issubdtype(tokens.dtype, np.integer)
            or tokens.min() < 0 or tokens.max() >= states):
        raise ValueError("Expected a nonempty batch of in-range state codes")
    batch, width = tokens.shape
    counts = np.broadcast_to(priors, (batch,states,states)).copy()
    predict = np.empty((batch,width,states), dtype=np.float64)
    index = np.arange(batch)
    for t in range(width):
        last = tokens[:, t]
        if t:
            counts[index, tokens[:, t-1], last] += 1.
        row = counts[index, last]
        predict[:, t] = row / row.sum(axis=-1,keepdims=True)
    return predict


def posterior_unigram(prefix: NDArray[np.int64], states: int) -> NDArray[np.float64]:
    """Laplace-normalized frequencies of symbols visible through each position."""
    counts = np.eye(states,dtype=np.float64)[prefix].cumsum(axis=1) + 1
    return counts / counts.sum(axis=-1,keepdims=True)
