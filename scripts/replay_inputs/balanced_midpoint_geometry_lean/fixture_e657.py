"""Independently check the balanced stencil with exact rational arithmetic."""

import json
from fractions import Fraction as F
from itertools import product


def mean(a, b):
    return (a + b) / 2


def difference(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def chord(f, h, d, p, q):
    return mean(f(h), f(d)) - mean(f(p), f(q))


def bfloat16_unit_binade():
    # Exponent zero and 7 stored fraction bits, on the positive [1,2) binade.
    return tuple(1 + F(mantissa, 128) for mantissa in range(128))


def nearest_complements(available, host, donor):
    m = mean(host, donor)
    pairs = [(p, q) for p, q in product(available, repeat=2)
             if host <= p <= q <= donor and p + q == host + donor]
    assert pairs
    best_distance = min(abs(m - p) for p, _ in pairs)
    return tuple((p, q) for p, q in pairs if abs(m - p) == best_distance)


def fixture():
    values = bfloat16_unit_binade()
    h = (values[0], values[0])
    d = (values[17], values[17])
    m = tuple(mean(x, y) for x, y in zip(h, d))
    assert m == (F(273, 256),) * 2 and m[0] not in values
    bracket = nearest_complements(values, h[0], d[0])
    assert bracket == ((F(136, 128), F(137, 128)),)
    lo, hi = bracket[0]
    # Mantissa 8 is even and is the ordinary coordinatewise midpoint on ties.
    assert (lo * 128).numerator % 2 == 0 and (hi * 128).numerator % 2 == 1
    p, q = (hi, lo), (lo, hi)
    e, full_ray = difference(p, m), difference(d, h)
    assert tuple(x + y for x, y in zip(p, q)) == tuple(x + y for x, y in zip(h, d))
    assert difference(m, q) == e and dot(e, full_ray) == 0
    radius_squared, full_squared = dot(e, e), dot(full_ray, full_ray)
    assert radius_squared == F(1, 32768) and radius_squared / full_squared == F(1, 34**2)
    assert radius_squared / full_squared < F(1, 16**2)

    def affine(x):
        return F(128, 17) * (sum(x) - 2)

    def response(x):
        return affine(x) + 8192 * (x[0] - x[1])**2

    nominal_ray_samples = 0
    for numerator in range(-32, 65):
        t = F(numerator, 32)
        along_ray = tuple(x + t * v for x, v in zip(h, full_ray))
        assert response(along_ray) == 2 * t
        nominal_ray_samples += 1

    # The transverse rank-one Hessian is 16384 (1,-1)(1,-1)^T.
    # Its largest eigenvalue is attained along e. The nominal-ray eigenvalue is zero.
    hessian = ((16384, -16384), (-16384, 16384))
    assert tuple(dot(row, e) for row in hessian) == tuple(32768 * x for x in e)
    assert tuple(dot(row, full_ray) for row in hessian) == (0, 0)
    envelope = F(32768, 2) * radius_squared
    assert response(h) == 0 and response(d) == 2
    assert chord(response, h, d, m, m) == 0
    assert chord(response, h, d, p, q) == -envelope == F(-1, 2)
    assert chord(affine, h, d, p, q) == 0
    assert chord(affine, h, d, (lo, lo), (lo, lo)) == F(1, 17)

    # Also cover both transverse signs, offsets and the radius-zero case.
    quadratic_cases = 0
    for curvature, slope, intercept, radius in product(
        [F(-7, 3), F(0), F(1, 5), F(9)], [F(-4), F(0), F(2, 7)],
        [F(-3, 2), F(0), F(4)], [F(0), F(1, 64), F(1), F(9, 4)]
    ):
        def g(t):
            return curvature * t * t / 2 + slope * t + intercept

        observed = abs(mean(g(-radius), g(radius)) - g(F(0)))
        assert observed == abs(curvature) * radius * radius / 2
        quadratic_cases += 1

    budget_cases = 0
    for computed, envelope_i in product(
        [F(i, 4) for i in range(-8, 9)], [F(i, 4) for i in range(5)]
    ):
        grid = [computed + F(i, 2) * envelope_i for i in range(-2, 3)]
        assert all(abs(outcome - computed) <= envelope_i for outcome in grid)
        if computed > envelope_i:
            assert all(outcome > 0 for outcome in grid)
        if computed < -envelope_i:
            assert all(outcome < 0 for outcome in grid)
        if abs(computed) == envelope_i:
            assert F(0) in grid
        budget_cases += 1

    return {
        "affine_chord": "0",
        "affine_singleton_chord": "1/17",
        "balanced_chord": "-1/2",
        "coordinate_grid_points": len(values),
        "full_response": "2",
        "nearest_complement_pair": [str(lo), str(hi)],
        "nominal_midpoint_is_representable": False,
        "nominal_ray_chord": "0",
        "nominal_ray_samples": nominal_ray_samples,
        "quadratic_cases": quadratic_cases,
        "radius_over_full_ray": "1/34",
        "radius_squared": str(radius_squared),
        "sign_envelope_cases": budget_cases,
        "transverse_bound_attained": str(envelope),
        "transverse_dot_nominal": "0",
    }


if __name__ == "__main__":
    print(json.dumps(fixture(), indent=2, sort_keys=True))
