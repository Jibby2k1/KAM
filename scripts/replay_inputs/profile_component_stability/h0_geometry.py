"""Exact finite H0 checks for paired, represented held-profile distance matrices."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np


STUDY = "kam-held-profile-finite-h0-geometry-v1"


@dataclass(frozen=True)
class Filtration:
    radii: tuple
    thresholds: np.ndarray


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def validate(matrix):
    require(isinstance(matrix, np.ndarray) and matrix.dtype == np.float64 and matrix.ndim == 2
            and matrix.shape[0] == matrix.shape[1] and matrix.shape[0] >= 2,
            "a square binary64 distance matrix with at least two labelled vertices is required")
    require(np.isfinite(matrix).all(), "complete finite pair distances are required; disconnected or missing edges are invalid")
    require((matrix >= 0.).all() and (matrix.diagonal() == 0.).all() and np.array_equal(matrix, matrix.T),
            "pair distances must be nonnegative, exactly symmetric, and have a zero diagonal")


def kruskal(matrix):
    """Kruskal merges by (weight, i, j) and fills each newly connected labelled pair."""
    validate(matrix)
    n = matrix.shape[0]
    parents = list(range(n))
    members = [[i] for i in range(n)]
    connected = np.zeros((n, n), dtype=np.float64)
    radii = []

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    edges = sorted((float(matrix[i, j]), i, j) for i in range(n) for j in range(i + 1, n))
    for radius, i, j in edges:
        a, b = root(i), root(j)
        if a == b:
            continue
        a_members, b_members = members[a], members[b]
        connected[np.ix_(a_members, b_members)] = radius
        connected[np.ix_(b_members, a_members)] = radius
        if (len(a_members), -a) < (len(b_members), -b):
            a, b = b, a
        members[a].extend(members[b])
        members[b].clear()
        parents[b] = a
        radii.append(radius + 0.)
        if len(radii) == n - 1:
            break
    require(len(radii) == n - 1, "the finite edge graph did not connect all labelled vertices")
    return Filtration(tuple(radii), connected)


def floyd_minimax(matrix):
    """Independent labelled minimax dynamic program, without a union-find or sorting edges."""
    validate(matrix)
    thresholds = matrix.copy()
    for k in range(len(thresholds)):
        thresholds = np.minimum(thresholds, np.maximum(thresholds[:, k, None], thresholds[None, k, :]))
    return thresholds


def deaths_from_labels(thresholds):
    """A vertex ceases to be its component's least label once it connects to a lower label."""
    return tuple(sorted(float(np.min(thresholds[i, :i])) + 0. for i in range(1, len(thresholds))))


def exact_word(number):
    return Fraction.from_float(float(number))


def ordered_l1(early_radii, late_radii):
    return sum((abs(exact_word(a) - exact_word(b)) for a, b in zip(early_radii, late_radii, strict=True)), Fraction())


def component_count_integral(early_radii, late_radii):
    """Integrate |#components_early(t) - #components_late(t)| over nonnegative t."""
    early, late = Counter(map(exact_word, early_radii)), Counter(map(exact_word, late_radii))
    require(sum(early.values()) == sum(late.values()), "paired filtrations must start with the same vertex count")
    total, previous, count_delta = Fraction(), Fraction(), 0
    for radius in sorted(early.keys() | late.keys()):
        require(radius >= 0, "merge radii must be nonnegative")
        total += abs(count_delta) * (radius - previous)
        count_delta += late[radius] - early[radius]
        previous = radius
    require(count_delta == 0, "the paired component counts do not agree after the last merger")
    return total


def maximum_exact_difference(first, second):
    return max((abs(exact_word(a) - exact_word(b)) for a, b in zip(first, second, strict=True)), default=Fraction())


def absolute_rms(first, second):
    delta = np.abs(first - second)
    largest = float(np.max(delta))
    # Scaling before squaring keeps very small or large finite distances usable.
    return largest * math.sqrt(float(np.mean((delta / largest)**2))) if largest else 0.


def rational(number):
    return {"numerator": number.numerator, "denominator": number.denominator}


def binary64_or_none(number):
    try:
        return float(number)
    except OverflowError:
        return None


def checked_filtration(matrix):
    geometric = kruskal(matrix)
    independent = floyd_minimax(matrix)
    require(np.array_equal(geometric.thresholds, independent), "Kruskal labelled thresholds differ from Floyd minimax")
    require(geometric.radii == deaths_from_labels(independent), "Kruskal death radii differ from independent label minima")
    return geometric


def analyze(early, late, scale):
    """Report a single paired transition/fold without emitting any vertex- or pair-level data.

    The scale is fitted upstream on the opposite fold. All certificates concern
    the represented binary64 edge weights after applying that provided scale.
    """
    validate(early)
    validate(late)
    require(early.shape == late.shape, "paired filtrations require the same complete vertex roster and order")
    require(isinstance(scale, (float, int, np.floating)) and not isinstance(scale, (bool, np.bool_))
            and math.isfinite(scale) and scale > 0., "the frozen opposite-fold distance scale must be positive and finite")
    with np.errstate(over="ignore", under="ignore"):
        scaled_early = early * float(scale)
    validate(scaled_early)
    first, second = checked_filtration(scaled_early), checked_filtration(late)
    pairs = np.triu_indices(len(early), 1)
    first_paths, second_paths = first.thresholds[pairs], second.thresholds[pairs]
    edge_bound = maximum_exact_difference(scaled_early[pairs], late[pairs])
    ordered_drift = maximum_exact_difference(first.radii, second.radii)
    labelled_drift = maximum_exact_difference(first_paths, second_paths)
    require(ordered_drift <= edge_bound and labelled_drift <= edge_bound,
            "ordered radii or labelled connection thresholds violate their uniform edge-distance bound")
    paired_integral = ordered_l1(first.radii, second.radii)
    exact_sweep = component_count_integral(first.radii, second.radii)
    require(paired_integral == exact_sweep, "ordered death pairing and exact component-count sweep disagree")
    normalizer = sum(map(exact_word, second.radii), Fraction())
    normalized = paired_integral / normalizer if normalizer > 0 else None
    normalizer_status = "defined" if normalized is not None else "undefined_zero_late_radius_sum"
    normalized_words = binary64_or_none(normalized) if normalized is not None else None
    if normalized is not None and normalized_words is None:
        normalizer_status = "defined_exact_outside_binary64"
    drift_last = exact_word(second.radii[-1]) - exact_word(first.radii[-1])
    return {
        "study": STUDY, "vertices": len(early), "labelled_pairs": len(first_paths), "finite_mergers": len(first.radii),
        "radius_convention": "edge_included_at_distance_at_most_radius", "early_distance_scale": float(scale),
        "certificate_scope": "represented_binary64_distances_after_scaling_early",
        "merge_radii": {"ordered_l1": binary64_or_none(paired_integral),
                        "integrated_absolute_component_count_difference_exact": rational(exact_sweep),
                        "late_sum_normalizer": binary64_or_none(normalizer), "late_sum_normalizer_exact": rational(normalizer),
                        "normalized_ordered_l1": normalized_words, "normalization_status": normalizer_status,
                        "normalized_ordered_l1_exact": rational(normalized) if normalized is not None else None,
                        "scaled_early_last_merger": first.radii[-1], "late_last_merger": second.radii[-1],
                        "signed_last_merger_change": float(drift_last), "max_absolute_ordered_drift": float(ordered_drift)},
        "labelled_connections": {"absolute_rms_drift": absolute_rms(first_paths, second_paths),
                                 "max_absolute_drift": float(labelled_drift)},
        "uniform_edge_bound": {"max_absolute_distance_change": float(edge_bound), "bound_exact": rational(edge_bound),
                               "max_ordered_drift_exact": rational(ordered_drift), "max_labelled_drift_exact": rational(labelled_drift),
                               "ordered_radii_within_bound": True, "labelled_thresholds_within_bound": True},
        "independent_parity": {"kruskal_equals_floyd_labelled_thresholds": True,
                               "ordered_radii_equal_floyd_least_label_minima": True,
                               "ordered_death_l1_equals_exact_component_count_sweep": True},
    }
