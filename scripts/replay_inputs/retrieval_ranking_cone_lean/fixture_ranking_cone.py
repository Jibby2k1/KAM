"""Exact arithmetic checks, independent of the Lean convex-certificate construction."""
from fractions import Fraction as F
from itertools import combinations, product
import json


def dot(x, y):
    return x[0] * y[0] + x[1] * y[1]


def cross(x, y):
    return x[0] * y[1] - x[1] * y[0]


def add(x, y):
    return x[0] + y[0], x[1] + y[1]


def scale(s, x):
    return s * x[0], s * x[1]


def cone_witness(points, z):
    """Search exact one- and two-ray representations by determinants."""
    for x in points:
        if cross(x, z) == 0 and dot(x, z) > 0:
            return [(x, F(dot(x, z), dot(x, x)))]
    for x, y in combinations(points, 2):
        det = cross(x, y)
        if det:
            a = F(cross(z, y), det)
            b = F(cross(x, z), det)
            if a >= 0 and b >= 0:
                return [(x, a), (y, b)]
    return None


def validate_cone(points, z, witness):
    assert all(x in points and weight >= 0 for x, weight in witness)
    assert tuple(sum(x[i] * a for x, a in witness) for i in range(2)) == z
    if scale(-1, z) in points:
        raise AssertionError("A strictly feasible D cannot already contain this reversed vector")
    augmented_mass = 1 + sum(a for _, a in witness)
    dual = [(x, a / augmented_mass) for x, a in witness]
    dual.append((scale(-1, z), 1 / augmented_mass))
    assert sum(a for _, a in dual) == 1
    assert tuple(sum(x[i] * a for x, a in dual) for i in range(2)) == (0, 0)


def fits(points, w):
    return all(dot(w, x) > 0 for x in points)


def validate_unidentified(points, z):
    # Among the two perpendicular directions, one is strictly feasible.
    start = (-z[1], z[0])
    zero = start if fits(points, start) else scale(-1, start)
    assert fits(points, zero) and dot(zero, z) == 0
    bound = max(abs(dot(z, x)) for x in points)
    epsilon = F(min(dot(zero, x) for x in points), 2*bound) if bound else F(1)
    positive = add(zero, scale(epsilon, z))
    negative = add(zero, scale(-epsilon, z))
    assert fits(points, positive) and fits(points, negative)
    assert dot(positive, z) > 0 > dot(negative, z)


def main():
    rays = tuple(product(range(1, 3), range(-2, 3)))
    targets = tuple(z for z in product(range(-2, 3), repeat=2) if z != (0, 0))
    counts = {"positive_cone": 0, "negative_cone": 0, "all_three_signs": 0}
    endpoints = 0
    already_negated_in_training = 0
    for size in range(1, len(rays) + 1):
        for points in combinations(rays, size):
            assert fits(points, (1, 0))
            low = min(F(y, x) for x, y in points)
            high = max(F(y, x) for x, y in points)
            for z in targets:
                positive = cone_witness(points, z)
                negative = cone_witness(points, scale(-1, z))
                # Independent 2D angular wedge test.
                in_wedge = z[0] != 0 and low <= F(z[1], z[0]) <= high
                assert bool(positive) == (in_wedge and z[0] > 0)
                assert bool(negative) == (in_wedge and z[0] < 0)
                assert not (positive and negative)
                if positive:
                    validate_cone(points, z, positive)
                    counts["positive_cone"] += 1
                elif negative:
                    validate_cone(points, scale(-1, z), negative)
                    counts["negative_cone"] += 1
                    already_negated_in_training += scale(-1, z) in points
                else:
                    validate_unidentified(points, z)
                    counts["all_three_signs"] += 1
                if in_wedge and F(z[1], z[0]) in (low, high):
                    endpoints += 1
    for j in range(1, 33):
        epsilon = F(1, 3**j)
        w = (epsilon, F(1, 2))
        assert dot(w, w) < 1 and fits([(1, 0), (0, 1)], w) and dot(w, (1, 0)) == epsilon
    assert sum(counts.values()) == ((1 << len(rays)) - 1) * len(targets)
    assert not fits([(1, 0), (-1, 0)], (1, 0))
    print(json.dumps({
        **counts, "closed_boundary_cases_identified": endpoints,
        "negative_target_already_observed": already_negated_in_training,
        "finitely_many_training_rosters": (1 << len(rays)) - 1,
        "nonzero_held_contrasts_per_roster": len(targets),
        "arbitrarily_small_positive_norm_bounded_fixture_checks": 32,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
