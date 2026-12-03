"""Outward local write-radius audit at an explicit real pure-dot query."""

from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as F
from math import isfinite, isqrt, nextafter

import numpy as np

DECIMAL_PRECISION = 80
EXACT_TAIL_LOGIT = -64
TAIL_UPPER = F(1, 1 << 64)  # exp(-64) < 2^-64


@dataclass(frozen=True, slots=True)
class RadiusAudit:
    status: str
    initial_cross_rank: int
    euclidean_radius_lower: float | None = None
    certified_target_inside_local_ball: bool | None = None
    target_distance_upper: float | None = None
    inverse_residual_upper: float | None = None
    right_inverse_norm_upper: float | None = None
    covariance_probability_l1_upper: float | None = None
    key_diameter_upper: float | None = None
    value_diameter_upper: float | None = None
    derivative_lipschitz_upper: float | None = None


def exact_words(array):
    """A matrix integer lift in one common power-of-two denominator."""
    ratios = [float(x).as_integer_ratio() for x in array.flat]
    scale = max(d.bit_length() - 1 for _, d in ratios)
    ints = [n << (scale - (d.bit_length() - 1)) for n, d in ratios]
    return np.array(ints, dtype=object).reshape(array.shape), 1 << scale


def sqrt_upper(x):
    """Dyadic upper enclosure obtained from an exact integer square root."""
    if not x:
        return F()
    n, d = x.numerator, x.denominator
    exponent = 58 - (n.bit_length() - d.bit_length()) // 2
    scaled_num = n << max(0, 2 * exponent)
    scaled_den = d << max(0, -2 * exponent)
    root = isqrt(scaled_num // scaled_den)
    root += root * root * scaled_den < scaled_num
    return F(root << max(0, -exponent), 1 << max(0, exponent))


def directed_float(value, upward):
    estimate = float(value)
    error = F(estimate) - value
    if upward and error < 0:
        estimate = nextafter(estimate, float("inf"))
    if not upward and error > 0:
        estimate = nextafter(estimate, 0.0)
    if not isfinite(estimate):
        raise ArithmeticError("outward enclosure does not fit a finite float")
    return estimate


def _frobenius_upper(integer_matrix, denominator):
    return sqrt_upper(F(sum(int(z) ** 2 for z in integer_matrix.flat), denominator**2))


def _diameter_upper(integer_matrix, denominator):
    widths = integer_matrix.max(axis=0) - integer_matrix.min(axis=0)
    return sqrt_upper(F(sum(int(z) ** 2 for z in widths), denominator**2))


def _exp_negative_bounds(n, denominator, lower_context, upper_context):
    if n == 0:
        return F(1), F(1)
    if n < EXACT_TAIL_LOGIT * denominator:
        return F(), TAIL_UPPER
    # The arguments are outward rounded exact dyadics. Decimal exp is nearest
    # correctly rounded, so the neighboring numbers enclose its exact value.
    n, denominator = Decimal(n), Decimal(denominator)
    lower_argument = lower_context.divide(n, denominator)
    upper_argument = upper_context.divide(n, denominator)
    lower = lower_context.next_minus(lower_context.exp(lower_argument))
    upper = upper_context.next_plus(upper_context.exp(upper_argument))
    return F(lower), F(upper)


def _pure_dot_probabilities(k_int, ks, query):
    t_int, ts = exact_words(query)
    raw_logits = k_int @ t_int
    shifted_logits = raw_logits - raw_logits.max()
    denominator = ks * ts
    down = Context(prec=DECIMAL_PRECISION, rounding=ROUND_FLOOR)
    up = Context(prec=DECIMAL_PRECISION, rounding=ROUND_CEILING)
    bounds = [_exp_negative_bounds(int(row), denominator, down, up) for row in shifted_logits]
    low_total, high_total = (sum(edge) for edge in zip(*bounds, strict=True))
    return [(a / high_total, b / low_total) for a, b in bounds]


def _covariance_numerators(k_int, v_int, w_int):
    mass = int(w_int.sum())
    vk = v_int.T @ (w_int[:, None] * k_int)
    mean_v, mean_k = w_int @ v_int, w_int @ k_int
    return mass * vk - np.outer(mean_v, mean_k), mass


def certify_local_radius(keys, values, base_query, anchor, target, proposed_inverse, rank):
    """Prove a lower bound for E702 at the exact real query represented by base_query.

    Inputs are finite binary64 arrays validated by the caller. Anchor and target
    are interpreted as exact normalized masses for the outward calculation.
    """
    if proposed_inverse is None:
        return RadiusAudit("numerical-cross-rank-deficient", rank)
    try:
        k, ks = exact_words(keys)
        v, vs = exact_words(values)
        w, _ = exact_words(anchor)
        p, _ = exact_words(target)
        inverse, ins = exact_words(proposed_inverse)
        jnum, mass = _covariance_numerators(k, v, w)
        product_den = mass**2 * ks * vs * ins
        numerator = jnum @ inverse
        for index in range(values.shape[1]):
            numerator[index, index] -= product_den
        approx_defect = _frobenius_upper(numerator, product_den)
        approximate_inverse_norm = _frobenius_upper(inverse, ins)
        keys_diameter = _diameter_upper(k, ks)
        values_diameter = _diameter_upper(v, vs)

        probabilities = _pure_dot_probabilities(k, ks, base_query)
        anchor_error = sum(max(abs(lo - F(int(x), mass)), abs(hi - F(int(x), mass)))
                           for (lo, hi), x in zip(probabilities, w, strict=True))
        defect = approx_defect + 3 * anchor_error * values_diameter * keys_diameter * approximate_inverse_norm
        common = dict(inverse_residual_upper=directed_float(defect, upward=True),
                      covariance_probability_l1_upper=directed_float(anchor_error, upward=True),
                      key_diameter_upper=directed_float(keys_diameter, upward=True),
                      value_diameter_upper=directed_float(values_diameter, upward=True))
        if defect >= 1:
            return RadiusAudit("inverse-residual-not-below-one", rank, **common)

        inverse_bound = approximate_inverse_norm / (1 - defect)
        lipschitz = values_diameter * keys_diameter**2 * inverse_bound**2
        if lipschitz <= 0:
            return RadiusAudit("positive-lipschitz-bound-unresolved", rank, **common)
        radius = F(3, 8) / lipschitz
        target_mass = int(p.sum())
        distance_num = (target_mass * w - mass * p) @ v
        distance = _frobenius_upper(distance_num, mass * target_mass * vs) + values_diameter * anchor_error
        return RadiusAudit(
            "outward-certified-e702-radius", rank,
            euclidean_radius_lower=directed_float(radius, upward=False),
            certified_target_inside_local_ball=distance <= radius,
            target_distance_upper=directed_float(distance, upward=True),
            right_inverse_norm_upper=directed_float(inverse_bound, upward=True),
            derivative_lipschitz_upper=directed_float(lipschitz, upward=True),
            **common,
        )
    except (ArithmeticError, ValueError):
        return RadiusAudit("outward-arithmetic-unresolved", rank)
