"""Independent exact fixtures for matched exposure and linearization geometry."""
from fractions import Fraction as Q
from itertools import product
import json


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def add(left, right):
    return tuple(a + b for a, b in zip(left, right, strict=True))


def scaled(factor, vector):
    return tuple(factor * component for component in vector)


def norm_sq(value):
    return dot(value, value)


def main():
    all_vectors = tuple(product(range(-2, 3), repeat=2))
    pairs = 0
    for common in all_vectors:
        for contrast in all_vectors:
            left = add(common, contrast)
            right = add(common, scaled(-1, contrast))
            assert dot(left, right) == norm_sq(common) - norm_sq(contrast)
            pair_sq_norm = norm_sq(common) + norm_sq(contrast)
            cross = 2 * dot(common, contrast)
            assert norm_sq(left) == pair_sq_norm + cross
            assert norm_sq(right) == pair_sq_norm - cross
            pairs += 1
    radius = Q(2, 3)
    a = (Q(3, 5), Q(4, 5))
    b = (Q(4, 5), Q(3, 5))
    chord_sq = norm_sq(scaled(radius, add(a, scaled(-1,b))))
    assert chord_sq == 2 * radius ** 2 * (1 - dot(a,b)) == Q(8,225)
    collinear_plus = (Q(7), Q(0))
    collinear_minus = (Q(1), Q(0))
    assert collinear_plus != collinear_minus
    assert scaled(Q(1,7), collinear_plus) == collinear_minus

    normal = (Q(1),Q(0))
    tangent = (Q(0),Q(4,13))
    amplitude = Q(3,13)
    g = add(scaled(-amplitude,normal),tangent)
    g_norm = Q(5,13)
    assert norm_sq(g) == g_norm**2
    proxy_gap = radius * g_norm + dot(g,scaled(radius,normal))
    assert proxy_gap == radius * norm_sq(tangent)/(g_norm+amplitude) == Q(4,39)

    g = (Q(2),Q(0))
    r = Q(1)
    proxy = (-Q(1),Q(0))
    feasible = tuple(v for a,b in product(range(-12,13),repeat=2)
                     if norm_sq(v := (Q(a,12),Q(b,12))) <= r**2)
    for x in feasible:
        diff = add(x,scaled(-1,proxy))
        assert norm_sq(diff) <= r*dot(g,diff)

    objective = lambda x: 2*x[0] + 2*x[0]**2
    optimum = (Q(-1,2), Q(0))
    assert all(objective(optimum) <= objective(x) for x in feasible)
    smoothness = Q(4)
    upper = (2*r/Q(2))*(smoothness*r**2/2)
    assert norm_sq(add(optimum,scaled(-1,proxy))) == Q(1,4) <= upper
    print(json.dumps({
        "generated_only": True, "exact_common_contrast_pairs": pairs,
        "same_direction_distinct_gradient_magnitudes": True,
        "normalized_squared_chord": str(chord_sq), "local_proxy_gap": str(proxy_gap),
        "support_point_checks": len(feasible),
    },sort_keys=True,indent=2))


if __name__ == "__main__":
    main()
