"""Common detached strength for two opposite cross-block pullbacks."""
from math import isfinite


def strength(reference_norm, cross_norm):
    if not (isfinite(reference_norm) and reference_norm >= 0
            and isfinite(cross_norm) and cross_norm >= 0):
        raise ValueError("invalid_E360_norm")
    if cross_norm == 0:
        return 1.0
    return min(1.0, 0.5 * (reference_norm / cross_norm))
