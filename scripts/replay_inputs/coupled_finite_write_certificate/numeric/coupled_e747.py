"""Certified finite chart bounds with one common query and two write witnesses."""
from decimal import Context, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as F

import numpy as np

from radius_e704 import DECIMAL_PRECISION, _exp_negative_bounds, exact_words, sqrt_upper

RADII = (1, 2, 4)
METHODS = ("target_secant", "target_taylor", "tangent_secant", "tangent_taylor")
MAX_EXPONENT = F(512)
DYADIC = 1 << 48


def upper_exp(x, contexts):
    return _exp_negative_bounds(x.numerator, x.denominator, *contexts)[1]


def length(vector):
    return sqrt_upper(sum((x * x for x in vector), F()))


def sum_rows(weights, rows):
    return tuple(sum((weight * value for weight, value in zip(weights, column, strict=True)), F())
                 for column in zip(*rows, strict=True))


def secant(upper, lower, limit):
    if not limit:
        return F(1), F()
    slope = (upper - lower) / (2 * limit)
    intercept = (upper + lower) / 2
    slope_rounded = F((slope * DYADIC).__floor__(), DYADIC)
    covered = intercept + abs(slope_rounded - slope) * limit
    return F((covered * DYADIC).__ceil__(), DYADIC), slope_rounded


def upper_bounds(rows, coefficients, radius, contexts):
    minus = tuple(max(-ci, F()) for ci in coefficients)
    neg_total = sum(minus)
    if not neg_total:
        return None, None
    if max(coefficients) <= 0:
        return -neg_total, -neg_total
    weighted_center = tuple(total / neg_total for total in sum_rows(minus, rows))
    shifted = [tuple(qij - ref for qij, ref in zip(qi, weighted_center, strict=True)) for qi in rows]
    gradient = sum_rows(coefficients, shifted)
    positives = [(delta, ci) for delta, ci in zip(shifted, coefficients, strict=True) if ci > 0]
    acc_secant = -neg_total
    acc_taylor = sum(coefficients)
    slopes = []
    slopes_rows = []
    for delta, ci in positives:
        limit = radius * length(delta)
        if limit > MAX_EXPONENT:
            return None, None
        e_upper, e_lower_node = upper_exp(limit, contexts), upper_exp(-limit, contexts)
        offset, slope = secant(e_upper, e_lower_node, limit)
        acc_secant += ci * offset
        acc_taylor += ci * (e_upper - 1 - limit)
        slopes.append(ci * slope)
        slopes_rows.append(delta)
    return (acc_secant + radius * length(sum_rows(slopes, slopes_rows)),
            acc_taylor + radius * length(gradient))


def certify(chart, values, projection, stock, mass, target, witnesses, beta):
    p, _ = exact_words(stock)
    p_sum = int(p.sum())
    t, ts = exact_words(target)
    target_sq = F(int(t @ t), ts * ts)
    if target_sq <= F(1, 10**12):
        return None
    v, vs = exact_words(values)
    ov, ovs = exact_words(projection)
    q, qs = exact_words(chart)
    rows = [tuple(F(int(x), qs) for x in row) for row in q]
    contexts = (Context(prec=DECIMAL_PRECISION, rounding=ROUND_FLOOR),
                Context(prec=DECIMAL_PRECISION, rounding=ROUND_CEILING))
    outcomes = []
    for witness in witnesses:
        u, us = exact_words(witness)
        u_sq = F(int(u @ u), us * us)
        gap = F(int(u @ t), us * ts) - sqrt_upper(u_sq * target_sq) / 10
        if gap <= 0:
            outcomes.extend(((False,) * len(RADII),) * 2)
            continue
        payoff = v @ (ov.T @ u)
        scale = vs * ovs * us
        theta = F(int(p @ payoff), p_sum * scale) + gap / F(float(mass))
        coefficients = tuple(F(int(pi), p_sum) * (F(int(vi), scale) - theta)
                             for pi, vi in zip(p, payoff, strict=True))
        bounds = [upper_bounds(rows, coefficients, F(abs(float(beta))) * factor, contexts)
                  for factor in RADII]
        for column in zip(*bounds, strict=True):
            hits = tuple(value is not None and value < 0 for value in column)
            outcomes.append(tuple(any(hits[i:]) for i in range(len(RADII))))
    return tuple(outcomes)
