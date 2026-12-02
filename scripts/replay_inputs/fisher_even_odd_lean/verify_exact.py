"""Independent exact-rational checks of the finite endpoint identities."""
from fractions import Fraction as Q
from itertools import product
import json


def variance(p, x):
    # Independent exact pair-difference covariance calculation.
    return sum(p[i] * p[j] * (x[i] - x[j])**2 for i in range(len(p)) for j in range(i))


def second_moment_centered(p, x):
    weighted_mean = sum(t * v for t, v in zip(p, x, strict=True))
    return sum(t * v*v for t, v in zip(p, x, strict=True)) - weighted_mean**2


def combine(a, b, sign):
    return tuple((x + sign*y)/2 for x, y in zip(a, b, strict=True))


def scale(values, t):
    return tuple(v/t for v in values)


def finite_rates(p, a, b, t):
    even = combine(a, b, 1)
    odd = combine(a, b, -1)
    symmetric = (variance(p, scale(a, t)) + variance(p, scale(b, t)))/2
    return symmetric, variance(p, scale(odd, t)), variance(p, scale(even, t))


def check():
    p_vectors = [tuple(Q(x, 4) for x in p) for p in product(range(5), repeat=3) if sum(p) == 4]
    endpoints = list(product((Q(-1), Q(0), Q(1)), repeat=3))
    radii = (Q(1, 8), Q(1, 4), Q(1, 2))
    paired = 0
    bounded = 0
    saturations = 0
    cap = Q(2, 3)
    for p in p_vectors:
        for a in endpoints:
            assert variance(p, a) == second_moment_centered(p, a)
            for b in endpoints:
                t = radii[paired % len(radii)]
                symmetric, odd, even = finite_rates(p, a, b, t)
                assert symmetric == odd + even and even >= 0
                change_a, change_b, change_base = Q(7, 5), Q(-6, 7), Q(21, 8)
                moved_a = tuple(v + change_a - change_base for v in a)
                moved_b = tuple(v + change_b - change_base for v in b)
                assert finite_rates(p, moved_a, moved_b, t) == (symmetric, odd, even)
                paired += 1
            for t in radii:
                natural_midpoint = tuple(t*t*cap*v for v in a)
                observed = variance(p, scale(natural_midpoint, t))
                assert 0 <= observed <= t*t*cap*cap
                bounded += 1
                saturations += observed == t*t*cap*cap
            # A constant midpoint can accompany arbitrary nontrivial odd motion.
            fixed_midpoint = Q(9, 7)
            plus = tuple(fixed_midpoint + v for v in a)
            minus = tuple(fixed_midpoint - v for v in a)
            symmetric, odd, even = finite_rates(p, plus, minus, Q(1, 8))
            assert symmetric == odd and even == 0
    assert saturations > 0
    equiprobable = (Q(1, 2), Q(1, 2))
    for t in radii:
        values = (t*t*cap, -t*t*cap)
        assert finite_rates(equiprobable, values, values, t) == (t*t*cap*cap, 0, t*t*cap*cap)

    # The decaying bound requires the t² displacement assumption. A fixed
    # nonuniform midpoint stays at the same unscaled displacement and grows
    # quadratically as the diagnostic divides by the decreasing radius.
    fixed = (Q(1, 100), Q(-1, 100))
    coarse = finite_rates(equiprobable, fixed, fixed, Q(1, 20))[2]
    half = finite_rates(equiprobable, fixed, fixed, Q(1, 40))[2]
    assert half == 4*coarse and coarse > 0
    return {'generated_only': True, 'probability_vectors_including_zero_mass': len(p_vectors),
            'finite_endpoint_and_gauge_checks': paired, 'quadratic_envelope_checks': bounded,
            'envelope_saturations': saturations, 'common_midpoint_zero_checks': len(p_vectors)*len(endpoints),
            'positive_two_class_sharp_radii': len(radii), 'fixed_nonuniform_midpoint_rate_ratio_at_half_radius': 4}


if __name__ == '__main__':
    print(json.dumps(check(), sort_keys=True, separators=(',', ':')))
