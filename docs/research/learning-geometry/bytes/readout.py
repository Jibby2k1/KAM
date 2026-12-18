"""Predict one byte from canonical completed histories and unfinished tokens."""

from dataclasses import dataclass
from functools import lru_cache
from math import exp, fsum, isclose, isfinite, log

MAX_WEIGHT = 1.0 - 1e-6
Distribution = tuple[float, ...]  # Index by byte value, 0 through 255.


@dataclass(frozen=True)
class Forecast:
    N: Distribution  # Force a boundary at the end of the visible bytes.
    U: Distribution  # Pool unfinished tokens, falling back to N.
    M: Distribution  # Pool all retained histories.
    C: Distribution  # Replace choices within unfinished cuts by smoothed counts.
    F: Distribution  # Mix N and U at a fixed weight.
    K: Distribution  # Only cuts consistent with the current tokenization.
    partial_mass: float  # Fraction of retained mass assigned to unfinished tokens.
    log_mass: float  # Natural log of total retained mass conditional on the anchor.


def fit_weight(calibration):
    """Fit a single F weight from held-out pairs (N[observed], U[observed])."""
    pairs = []
    for n, u in calibration:
        if not (0 <= n <= 1 and 0 <= u <= 1 and max(n, u) > 0):
            raise ValueError("expected two probabilities with positive maximum")
        # Common rescaling leaves the derivative unchanged.
        scale = max(n, u)
        pairs.append((n / scale, u / scale))

    def slope(w):
        return fsum((u - n) / ((1 - w) * n + w * u) for n, u in pairs)

    # The log score is concave. A flat objective (including no data) picks zero.
    if all(n > 0 for n, u in pairs) and slope(0.0) <= 0:
        return 0.0
    if slope(MAX_WEIGHT) >= 0:
        return MAX_WEIGHT
    lo, hi = 0.0, MAX_WEIGHT
    for _ in range(60):
        mid = (lo + hi) / 2
        if slope(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _pool(cuts):
    """Return the byte distribution and log mass of (log mass, row) pairs."""
    peak = max(score for score, _ in cuts)
    weights = [exp(score - peak) for score, _ in cuts]
    total = fsum(weights)
    row = tuple(fsum(w * p for w, p in zip(weights, column)) / total
                for column in zip(*(row for _, row in cuts)))
    return row, peak + log(total)


def readout(prefix, vocab, encode, probabilities, counts, *, anchor, weight):
    """Use only visible bytes. Token IDs index vocab, counts and model rows.

    encode(bytes) returns canonical token IDs. probabilities(tuple_of_ids)
    returns next-token probabilities, with the fixed anchor already in the
    supplied history. Pass raw training counts and a frozen F weight.
    """
    vocab, counts = tuple(vocab), tuple(counts)
    if not isinstance(prefix, bytes):
        raise TypeError("prefix must be bytes")
    if not vocab or any(not isinstance(t, bytes) or not t for t in vocab):
        raise ValueError("tokens must have nonempty byte spellings")
    if len(counts) != len(vocab) or any(type(c) is not int or c < 0 for c in counts):
        raise ValueError("expected a nonnegative integer count for each token")
    if not 0 <= weight <= MAX_WEIGHT:
        raise ValueError("weight outside the calibration range")

    def checked_ids(ids):
        ids = tuple(ids)
        if any(type(i) is not int or not 0 <= i < len(vocab) for i in ids):
            raise ValueError("invalid token ID")
        return ids

    anchor = checked_ids(anchor)

    @lru_cache(maxsize=None)
    def model(history):
        row = tuple(probabilities(history))
        if (len(row) != len(vocab) or any(not 0 <= p <= 1 for p in row)
                or not isclose(fsum(row), 1.0, rel_tol=1e-10)):
            raise ValueError("expected a normalized probability for each token")
        return row

    def canonical(data):
        ids = checked_ids(encode(data))
        if b"".join(vocab[i] for i in ids) != data:
            raise ValueError("encoding does not reproduce the visible bytes")
        return ids

    def path_score(ids):
        # Do not assign a probability to the anchor or append an end token.
        terms = []
        for k, token in enumerate(ids):
            p = model(anchor + ids[:k])[token]
            if p == 0:
                return float("-inf")
            terms.append(log(p))
        return fsum(terms)

    def votes(options, offset, scores, total):
        row = [0.0] * 256
        for i in options:
            row[vocab[i][offset]] += scores[i] / total
        return tuple(row)

    full = canonical(prefix)
    base = path_score(full)
    if not isfinite(base):
        raise ValueError("the completed canonical prefix must have positive mass")
    row = model(anchor + full)
    N = votes(range(len(vocab)), 0, row, fsum(row))
    boundary = [(base, N)]
    pending, replaced, kept = [], [], []
    prior = [c + 0.5 for c in counts]
    # A token must emit at least one byte beyond the visible suffix.
    for length in range(1, min(len(prefix) + 1, max(map(len, vocab)))):
        suffix = prefix[-length:]
        options = [i for i, t in enumerate(vocab)
                   if len(t) > length and t.startswith(suffix)]
        if not options:
            continue
        ids = canonical(prefix[:-length])
        score = path_score(ids)
        if not isfinite(score):
            continue
        row = model(anchor + ids)
        mass = fsum(row[i] for i in options)
        if mass == 0:
            continue
        score += log(mass)
        cut = (score, votes(options, length, row, mass))
        pending.append(cut)
        if ids == full[:len(ids)]:
            kept.append(cut)
        # C preserves this cut's full model mass, including its history.
        size = fsum(prior[i] for i in options)
        replaced.append((score, votes(options, length, prior, size)))

    if not pending:
        return Forecast(N, N, N, N, N, N, 0.0, base)
    U, log_partial = _pool(pending)
    M, log_mass = _pool(boundary + pending)
    C, _ = _pool(boundary + replaced)
    K, _ = _pool(boundary + kept)
    F = tuple((1 - weight) * n + weight * u for n, u in zip(N, U))
    return Forecast(N, U, M, C, F, K, exp(log_partial - log_mass), log_mass)
