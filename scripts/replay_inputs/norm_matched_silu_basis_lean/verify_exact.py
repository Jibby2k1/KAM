"""Recheck the score ordering with exact rational coefficient arithmetic."""
from fractions import Fraction
from itertools import product
import json


def transpose(a):
    return (a[1], a[0])


def reflect(a):
    return (-a[0], a[1])


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def main():
    q, first, second = (2, 1), (2, 0), (0, 2)
    assert dot(q, first) == dot(reflect(q), reflect(first))
    assert dot(q, second) == dot(reflect(q), reflect(second))

    equality = reversals = 0
    # Raw coefficients are scaled by log(2). Exact sigmoid values at multiples
    # of this point use integer powers of 2. The common positive scale cancels.
    for numerator in range(609):
        a = Fraction(numerator, 608)
        def interpolate(k):
            return (1-a)*k + a*k/(1 + Fraction(2)**(-k))

        p = tuple(interpolate(k) for k in q)
        n = tuple(interpolate(k) for k in reflect(q))
        assert p[0] > p[1] > 0 and n[0] < 0 < n[1]
        assert dot(p, first) > dot(p, second)
        assert (dot(n, reflect(first)) < dot(n, reflect(second))) == (a > Fraction(15, 19))
        equality += dot(n, reflect(first)) == dot(n, reflect(second))
        reversals += dot(n, reflect(first)) < dot(n, reflect(second))
        for raw, transformed in ((q, p), (reflect(q), n)):
            squared_scale = Fraction(dot(raw, raw)) / dot(transformed, transformed)
            assert squared_scale * dot(transformed, transformed) == 5
        for u in product(range(-2, 3), repeat=2):
            assert tuple(map(interpolate, transpose(u))) == transpose(tuple(map(interpolate, u)))
    assert equality == 1 and reversals == 128
    print(json.dumps({"interpolation_points": 609, "ties_at_exact_threshold": equality,
                      "strict_reversals": reversals, "coordinate_permutation_checks": 609 * 25,
                      "exact_fixture_scale": "real log(2) cancels"}, sort_keys=True))


if __name__ == "__main__":
    main()
