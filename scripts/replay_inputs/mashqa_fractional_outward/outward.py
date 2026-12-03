"""Outward binary64 intervals built from bounded exact int64 matrix products."""

from math import frexp, ldexp
import numpy as np


QUANT_BITS = 40
LIMB_BITS = 20
LIMB = 1 << LIMB_BITS


def demand(ok, reason):
    if not ok:
        raise ValueError("fractional-dual-" + reason)


def lower(x):
    return np.nextafter(x, -np.inf)


def upper(x):
    return np.nextafter(x, np.inf)


def exact(x):
    return x, x


def plus(a, b):
    return lower(a[0] + b[0]), upper(a[1] + b[1])


def minus(a, b):
    return lower(a[0] - b[1]), upper(a[1] - b[0])


def multiply(a, b):
    corners = [u * v for u in a for v in b]
    return lower(np.minimum.reduce(corners)), upper(np.maximum.reduce(corners))


def positive_scale(a, factor):
    demand(factor > 0 and np.isfinite(factor), "positive-exact-scale")
    return lower(a[0] / factor), upper(a[1] / factor)


def square(a):
    lo, hi = a
    absolutely_upper = np.maximum(abs(lo), abs(hi))
    absolutely_lower = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(abs(lo), abs(hi)))
    return np.maximum(0.0, lower(absolutely_lower * absolutely_lower)), upper(absolutely_upper * absolutely_upper)


def sum_out(x, axis, up):
    spread = np.moveaxis(np.asarray(x, dtype=np.float64), axis, 0)
    total = np.zeros(spread.shape[1:], dtype=np.float64)
    direction = upper if up else lower
    for row in spread:
        total = direction(total + row)
    return total


def add_all(a, axis):
    return sum_out(a[0], axis, False), sum_out(a[1], axis, True)


def widen(a, radius):
    return lower(a[0] - radius), upper(a[1] + radius)


def radius_at(a, midpoint):
    return upper(np.maximum(np.abs(a[0] - midpoint), np.abs(a[1] - midpoint)))


def abs_upper(a):
    return np.maximum(np.abs(a[0]), np.abs(a[1]))


def quantize(data):
    maxval = float(np.max(abs(data), initial=0.0))
    demand(maxval <= 2.0**60 and np.isfinite(maxval), "quantizer-range")
    exponent = max(-240, frexp(maxval)[1] - QUANT_BITS)
    q = np.rint(np.ldexp(data, -exponent)).astype(np.int64)
    demand(np.max(np.abs(q), initial=0) <= 1 << QUANT_BITS, "quantizer-integer-budget")
    return q, exponent


def dot_interval(a, b):
    """Enclose the exact dot matrix of the supplied, fixed binary64 values."""
    demand(a.dtype == b.dtype == np.float64 and a.ndim == b.ndim == 2 and
           a.shape[1] == b.shape[0] and 0 < a.shape[1] <= 2048 and
           np.isfinite(a).all() and np.isfinite(b).all(), "finite-matmul-frame")
    if not np.any(a) or not np.any(b):
        return exact(np.zeros((a.shape[0], b.shape[1]), dtype=np.float64))
    aq, ax = quantize(a)
    bq, bx = quantize(b)
    ah, al = np.divmod(aq, LIMB)
    bh, bl = np.divmod(bq, LIMB)
    # Every partial sum also lies in this bound. All masked signs are real int64.
    n = a.shape[1]
    demand(2 * n * LIMB**2 <= 1 << 53, "exact-limb-sum-budget")
    hh = ah @ bh
    ll = al @ bl
    cross = ah @ bl + al @ bh
    exponent = ax + bx
    parts = [np.ldexp(word.astype(np.float64), exponent + scale)
             for word, scale in ((hh, 2 * LIMB_BITS), (cross, LIMB_BITS), (ll, 0))]
    rounded = plus(plus(exact(parts[0]), exact(parts[1])), exact(parts[2]))
    # |A B - A_q B_q| <= eps_A |B_q|_1 + eps_B |A_q|_1 + n eps_A eps_B.
    norm_a = np.ldexp(np.abs(aq).sum(axis=1).astype(np.float64), ax)
    norm_b = np.ldexp(np.abs(bq).sum(axis=0).astype(np.float64), bx)
    eps_a, eps_b = ldexp(1.0, ax - 1), ldexp(1.0, bx - 1)
    radius = upper(upper(upper(eps_a * norm_b)[None, :] + upper(eps_b * norm_a)[:, None])
                   + upper(n * upper(eps_a * eps_b)))
    return widen(rounded, radius)


def raw_tensor_gram(projected, keys):
    # The stored projected/query and key values are the exact numeric inputs.
    return multiply(dot_interval(projected, projected.T), dot_interval(keys, keys.T))


def schur_enclosure(nominal_raw, raw_bounds, anchor_count, ridge):
    """Validate a ridge Schur complement by variational correction with A ≥ λI."""
    a, rho = anchor_count, ridge
    demand(type(a) is int and 0 < a < len(nominal_raw) and rho > 0, "schur-frame")
    raw_lo, raw_hi = raw_bounds
    A0 = nominal_raw[:a, :a]
    C = nominal_raw[:a, a:]
    F = nominal_raw[a:, a:]
    shift = rho * np.eye(a, dtype=np.float64)
    A = A0 + shift
    A_true = plus((raw_lo[:a, :a], raw_hi[:a, :a]), exact(shift))
    raw_delta = max(float(np.max(radius_at(raw_bounds, nominal_raw))),
                    float(np.max(radius_at(A_true, A))))
    X = np.linalg.solve(A, C)
    residual_bounds = minus(exact(C), dot_interval(A, X))
    r_mid = C - A @ X
    residual_representation = float(np.max(radius_at(residual_bounds, r_mid)))
    exact_r_magnitude = float(np.max(abs_upper(residual_bounds)))
    x_norm = float(np.max(sum_out(np.abs(X), 0, True)))
    one_plus = upper(1.0 + x_norm)
    z = minus(minus(exact(F), dot_interval(C.T, X)), dot_interval(X.T, r_mid))
    # Exact Schur = F-CᵀX-Xᵀ(C-AX) minus EᵀA⁻¹E.
    spread = upper(upper(x_norm * residual_representation) +
                   upper(raw_delta * upper(one_plus * one_plus)))
    row_residual = upper(exact_r_magnitude + upper(raw_delta * one_plus))
    correction = upper(upper(a * upper(row_residual * row_residual)) / rho)
    verified = widen(z, upper(spread + correction))
    # Use PSD symmetry for an intersection, preserving every true entry.
    verified = np.maximum(verified[0], verified[0].T), np.minimum(verified[1], verified[1].T)
    demand(np.isfinite(verified[0]).all() and np.isfinite(verified[1]).all() and
           np.all(verified[0] <= verified[1]), "consistent-ridge-schur-enclosure")
    return verified, {"raw_gram_max_radius": raw_delta, "anchor_solution_max_l1": x_norm,
                      "anchor_residual_absolute_bound": float(row_residual),
                      "schur_solve_correction_bound": float(correction)}
