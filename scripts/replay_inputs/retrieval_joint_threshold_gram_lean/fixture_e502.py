"""Independent exact-rational replay of E502 threshold and Gram certificates."""
from fractions import Fraction as F
from itertools import product
import json
import sys

VALUES = tuple(F(i, 2) for i in range(-2, 3))


def candidate_thresholds(boundaries):
    points = sorted(set(boundaries))
    return points + [(a + b) / 2 for a, b in zip(points, points[1:])]


def local_trials():
    sides = [(x,) for x in VALUES] + list(product(VALUES, repeat=2))
    strict_cases, margin_cases = 0, 0
    for positive, negative in product(sides, repeat=2):
        comparisons = list(product(positive, negative))
        strict = all(n < p for p, n in comparisons)
        thresholds = candidate_thresholds(positive + negative)
        assert any(all(n < t < p for p, n in comparisons) for t in thresholds) == strict
        for margin in (F(-1, 4), F(0), F(1, 4), F(1)):
            boundaries = [p - margin for p in positive] + [n + margin for n in negative]
            witness = any(all(n + margin <= t <= p - margin for p, n in comparisons)
                          for t in candidate_thresholds(boundaries))
            assert witness == all(2 * margin <= p - n for p, n in comparisons)
            margin_cases += 1
        strict_cases += 1
    return strict_cases, margin_cases


def fixed_ray_trials():
    # One-dimensional bilinear scores are sufficient to enumerate signed directions, ties and obstructions.
    total, strict, nonstrict = 0, 0, 0
    slopes = [(q, a, b) for q in (-1, 1) for a, b in product(VALUES, repeat=2)]
    for (q0, a0, b0), (q1, a1, b1) in product(slopes, repeat=2):
        for w in (F(-3, 2), F(0), F(1, 3), F(2)):
            raw = [(q0 * w * a0, q0 * w * b0), (q1 * w * a1, q1 * w * b1)]
            gaps = [p - n for p, n in raw]
            if all(gap > 0 for gap in gaps):
                c = max(F(2) / gap for gap in gaps)
                for p, n in raw:
                    t = c * (p + n) / 2
                    assert c * p >= t + 1 and c * n <= t - 1
                assert any((c * p) - (c * n) == 2 for p, n in raw)
                strict += 1
            else:
                for c in (F(1, 16), F(1), F(7), F(1000)):
                    assert any(c * p - 1 < c * n + 1 for p, n in raw)
                nonstrict += 1
            total += 1
    assert strict > 0 and nonstrict > 0
    return total, strict, nonstrict


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), F(0))


def full_features(u, k):
    return tuple(x * y for x in u for y in k)


def grams():
    vectors = tuple(product((F(-1, 2), F(0), F(2, 3)), repeat=2))
    # Contrasts are constructed as actual differences, with query/key lengths deliberately different.
    q_bank = [(i, tuple(x - y for x, y in zip(u, (F(1, 4),F(0)))), k + (F(1, 3),))
              for i, u in enumerate(vectors[:3]) for k in vectors]
    comparisons = 0
    for (origin, q, k), (other, r, s) in product(q_bank, repeat=2):
        A, B = full_features(q,k), full_features(r,s)
        assert dot(A,B) == dot(q,r) * dot(k,s)
        first = tuple(F(-1) if i == origin else F(0) for i in range(3))
        second = tuple(F(-1) if i == other else F(0) for i in range(3))
        assert dot(A + first, B + second) == dot(q,r) * dot(k,s) + int(origin == other)
        comparisons += 1
    return comparisons


def constructed_examples():
    positive_negative = [(F(2), F(1)), (F(0), F(-1))]
    for (p, n), t in zip(positive_negative, [F(3),F(-1)]):
        assert 2*p == t+1 and 2*n == t-1
    cutoffs = candidate_thresholds([x for pair in positive_negative for x in pair])
    assert not any(all(n < t < p for p, n in positive_negative) for t in cutoffs)

    # These rank-one comparison directions are strict in isolation, opposed in a shared scalar map.
    q_left, q_right = (F(1),), (F(-1),)
    key_difference = (F(1),)
    left, right = full_features(q_left, key_difference), full_features(q_right, key_difference)
    assert dot(left,left) == dot(right,right) == F(1) and dot(left,right) == F(-1)
    assert dot(left, (F(1),)) > 0 and dot(right, (F(-1),)) > 0
    for w in VALUES:
        assert not (dot(left,(w,)) > 0 and dot(right,(w,)) > 0)

    # Finite strict separation can need an arbitrarily large common positive rescaling.
    tiny = F(1, 65536)
    c = 2 / tiny
    assert c * tiny == 2 and (c - 1) * tiny < 2
    return {"example_thresholds_after_scaling": ["3","-1"], "example_shared_scale": "2",
            "opposed_pair_gram_entry": "-1", "smallest_gap_example": str(tiny), "tight_scale_on_smallest_gap": str(c)}


if __name__ == "__main__":
    local, margin = local_trials()
    all_rays, strict_rays, obstructed_rays = fixed_ray_trials()
    receipt = {"study":"e502-exact-rational-fixture-v1", "finite_inventory_strict_cases":local,
               "finite_inventory_margin_cases":margin, "shared_weight_ray_cases":all_rays,
               "strict_shared_weight_ray_cases":strict_rays,"nonstrict_shared_weight_ray_cases":obstructed_rays,
               "rectangular_gram_and_affine_cases":grams(),"constructed_examples":constructed_examples()}
    print(json.dumps(receipt, sort_keys=True, separators=(",",":")))
