"""Least Euclidean correction and a matched chord control."""
from math import isfinite, sqrt


def multipliers(a, b, correlation):
    if not all(isfinite(x) for x in (a, b, correlation)) or abs(correlation) >= 1:
        raise ValueError("invalid two-normal projection")
    if a <= 0 and b <= 0:
        return 0., 0., "unchanged"
    if a > 0 and b-correlation*a <= 0:
        return a, 0., "first-only"
    if b > 0 and a-correlation*b <= 0:
        return 0., b, "second-only"
    determinant = 1 - correlation*correlation
    return (a-correlation*b)/determinant, (b-correlation*a)/determinant, "both-active"


def chord_coordinates(anchor_length, proposal_length, change):
    if min(anchor_length, proposal_length) <= 0 or change < 0:
        raise ValueError("nonpositive matched-step geometry")
    a, p, c = (v/anchor_length for v in (anchor_length, proposal_length, change))
    parallel = (a*a+p*p-c*c)/2
    remainder = p*p-parallel*parallel
    if remainder < -1e-12:
        raise ValueError("unrealizable matched-step norm and chord")
    return anchor_length*parallel, anchor_length*sqrt(max(0.,remainder))
