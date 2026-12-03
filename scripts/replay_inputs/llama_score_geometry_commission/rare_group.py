"""Stock-only rare-group interventions within a fixed candidate key inventory."""

import numpy as np

from score_geometry import project_score_residual, tilted_distribution

ARMS = ("stock", "energy", "rare_mass_held", "equal_stock_mass_held")


def hold_conditional(stock, changed, membership):
    """Preserve edited conditionals on a possibly fractional partition."""
    p, q, a = tuple(np.asarray(x, dtype=np.float64) for x in (stock, changed, membership))
    if p.shape != q.shape or p.shape != a.shape or np.any(a < 0) or np.any(a > 1):
        raise ValueError("invalid split partition")
    if not np.any(a):
        return q.copy()
    u = float(p @ a)
    left = float(q @ a)
    right = float(q @ (1-a))
    if min(u, 1-u, left, right) <= 0:
        raise ValueError("degenerate split partition")
    inside = u * (q*a)/left
    outside = (1-u) * (q*(1-a))/right
    return inside + outside


def highest_stock_split(stock, eligible, mass):
    p = np.asarray(stock, dtype=np.float64)
    chosen = np.flatnonzero(eligible)
    chosen = chosen[np.argsort(-p[chosen], kind="stable")]
    running = np.cumsum(p[chosen])
    previous = np.r_[0., running[:-1]] if len(running) else running
    fractional = np.zeros(len(p))
    fractional[chosen] = np.clip((mass-previous)/p[chosen], 0., 1.)
    if abs(float(p @ fractional) - mass) > 1e-13:
        raise ValueError("equal-stock comparator could not match the rare group")
    return fractional


def energy_residual(p, keys):
    metric = np.linspace(.5, 1.5, keys.shape[1])
    energy = -.5 * (keys**2) @ metric
    residual = project_score_residual(p, keys, energy)
    rms = float(np.sqrt(p @ residual**2))
    if rms <= 1e-12:
        return np.zeros_like(residual)
    return residual / rms


def paragraph_keys(size, spans):
    eligible = np.zeros(size, dtype=bool)
    for start, end in spans:
        if not 0 <= start < end <= size or eligible[start:end].any():
            raise ValueError("paragraph spans must be nonempty and disjoint")
        eligible[start:end] = True
    if not eligible.any():
        raise ValueError("a nonempty paragraph key bank is required")
    return eligible


def rare_membership(stock, eligible):
    return eligible & (stock < .1 / len(stock))


def score_diagnostics(stock, edited):
    """Use centered log ratios to remove the softmax row-offset freedom."""
    log_ratio = np.log(edited) - np.log(stock)
    centered = log_ratio - stock @ log_ratio
    return float(np.sqrt(stock @ (centered ** 2))), float(np.ptp(log_ratio))


def interventions(stock, direction, spans, amplitude, finite_cap):
    p = np.asarray(stock, dtype=np.float64)
    eligible = paragraph_keys(len(p), spans)
    if not np.isfinite(amplitude) or not np.isfinite(finite_cap) or finite_cap <= 0:
        raise ValueError("finite amplitude and positive finite cap are required")
    maximum = np.max(np.abs(direction))
    signed = np.copysign(min(abs(amplitude), finite_cap/maximum), amplitude) if maximum else 0.
    q = tilted_distribution(p, signed*direction)
    rare = rare_membership(p, eligible)
    control = highest_stock_split(p, eligible, float(p @ rare))
    weights = p, q, hold_conditional(p, q, rare), hold_conditional(p, q, control)
    return dict(zip(ARMS, weights, strict=True)), rare, float(signed)
