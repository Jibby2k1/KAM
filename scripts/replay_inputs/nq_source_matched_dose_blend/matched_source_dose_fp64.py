"""Endpoint-preserving binary64 calibration of represented BF16 source doses."""

from bisect import bisect_left
import math

import torch

from matched_source_dose import (
    DENOMINATOR, DoseMatch, RayMatch, Sample, _check_banks, _check_gates, _empty, _finish,
    _norm, _require, _round, same_words,
)


class RayIssue(ValueError):
    """A finite bank failed a local numeric or coordinate-range check."""


def blend_words(host, endpoint, host64, endpoint64, numerator):
    """Use a dyadic convex blend with verbatim representations at both endpoints."""
    if numerator == 0:
        return host
    if numerator == DENOMINATOR:
        return endpoint
    alpha = numerator / DENOMINATOR
    # Separate eager operations. For BF16 endpoints and this grid both products
    # are exact binary64 numbers. The sum and storage cast are rounded.
    left = host64 * (1. - alpha)
    right = endpoint64 * alpha
    return (left + right).to(torch.bfloat16)


def _legacy_fp32_exact(host, endpoint):
    host32 = host.float()
    delta32 = endpoint.float() - host32
    return same_words(_round(host32, delta32, DENOMINATOR), endpoint)


def _one(host, endpoint, target, *, min_cosine, atol, rtol) -> RayMatch:
    if not bool(torch.isfinite(endpoint).all()):
        return _empty("nonfinite_endpoint")
    h64, e64 = host.double(), endpoint.double()
    step64 = e64 - h64
    full = _norm(step64)
    legacy_exact = _legacy_fp32_exact(host, endpoint)
    if not math.isfinite(full):
        return _empty("nonfinite_full_frobenius", endpoint_exact=legacy_exact)
    low, high = Sample(0, 0.), Sample(DENOMINATOR, full)

    def finish(selected, lower, upper, reason, in_range):
        words = blend_words(host, endpoint, h64, e64, selected.numerator)
        return _finish(target, (selected, words), lower, upper, reason, in_range, host, endpoint,
                       h64, step64, full, legacy_exact, min_cosine, atol, rtol)

    if target == 0:
        return finish(low, low, low, "zero_target", True)
    if full == 0:
        return finish(low, low, high, "zero_endpoint_dose", False)

    min_word, max_word = torch.minimum(host, endpoint), torch.maximum(host, endpoint)
    visited = [0, DENOMINATOR]
    distances = {0: 0., DENOMINATOR: full}
    grid = range(DENOMINATOR + 1)

    def distance(numerator):
        cached = distances.get(numerator)
        if cached is not None:
            return cached
        words = blend_words(host, endpoint, h64, e64, numerator)
        if not bool(torch.isfinite(words).all()):
            raise RayIssue("nonfinite_candidate")
        if not bool(((min_word <= words) & (words <= max_word)).all()):
            raise RayIssue("candidate_out_of_endpoint_range")
        value = _norm(words.double() - h64)
        if not math.isfinite(value):
            raise RayIssue("nonfinite_candidate_frobenius")
        slot = bisect_left(visited, numerator)
        if not distances[visited[slot - 1]] <= value <= distances[visited[slot]]:
            raise RayIssue("represented_norm_not_monotone")
        visited.insert(slot, numerator)
        distances[numerator] = value
        return value

    def earliest(sample):
        if sample.frobenius == 0:
            return low
        index = bisect_left(grid, sample.frobenius, hi=sample.numerator + 1, key=distance)
        if distance(index) != sample.frobenius:
            raise RayIssue("earliest_plateau_distance_mismatch")
        return Sample(index, sample.frobenius)

    try:
        if target > full:
            return finish(earliest(high), high, None, "target_above_endpoint", False)
        upper_index = bisect_left(grid, target, key=distance)
        if not 1 <= upper_index <= DENOMINATOR:
            raise RayIssue("missing_in_range_bracket")
        lower = Sample(upper_index - 1, distance(upper_index - 1))
        upper = Sample(upper_index, distance(upper_index))
        if not lower.frobenius < target <= upper.frobenius:
            raise RayIssue("invalid_neighbor_bracket")
        choose_lower = target - lower.frobenius <= upper.frobenius - target
        selected = earliest(lower) if choose_lower else upper
        status = "zero_candidate_dose" if selected.frobenius == 0 else "bracketed"
        return finish(selected, lower, upper, status, True)
    except RayIssue as issue:
        return _empty(str(issue), full=full, endpoint_exact=legacy_exact)


@torch.no_grad()
def match_dose(host, endpoint_x, endpoint_u, target, *, min_cosine=None, atol=None, rtol=None) -> DoseMatch:
    """Select both nearest represented dose words, with a global earliest-index tie rule.

    The diagnostic `fp32_endpoint_words_exact` still evaluates the original
    FP32 subtraction-first reconstruction. Its value does not affect eligibility.
    Other output fields and optional gates match the original helper ABI.
    """
    _check_banks(host, endpoint_x, endpoint_u)
    _check_gates(min_cosine, atol, rtol)
    _require(type(target) in (float, int), "target must be a numeric Frobenius distance")
    target = float(target)
    input_checks = (same_words(host, endpoint_x), same_words(host, endpoint_u), same_words(endpoint_x, endpoint_u))
    if not math.isfinite(target) or target < 0:
        reason = "nonfinite_target" if not math.isfinite(target) else "negative_target"
        return DoseMatch(target, _empty(reason), _empty(reason), *input_checks, None)
    if not bool(torch.isfinite(host).all()):
        return DoseMatch(target, _empty("nonfinite_host"), _empty("nonfinite_host"), *input_checks, None)
    x, u = (_one(host, end, target, min_cosine=min_cosine, atol=atol, rtol=rtol) for end in (endpoint_x, endpoint_u))
    issued_equal = same_words(x.words, u.words) if x.words is not None and u.words is not None else None
    return DoseMatch(target, x, u, *input_checks, issued_equal)
