"""Independent rational support witnesses for the two-dimensional worked cap."""
from fractions import Fraction as Q
import json


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def norm_sq(x):
    return dot(x, x)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def mul(s, x):
    return tuple(s * y for y in x)


def subtract(a, b):
    return add(a, mul(-1, b))


def unit_circle(x):
    return ((1 - x**2) / (1 + x**2), (2 * x) / (1 + x**2))


def linear_support(direction, threshold, transverse):
    a, b = direction
    assert norm_sq(direction) == 1 and threshold**2 + transverse**2 == 1
    if a >= threshold:
        return Q(1), direction
    witness = (threshold, transverse if b >= 0 else -transverse)
    return dot(direction, witness), witness


def quadratic(gradient, anchor, c, state):
    scalar = dot(gradient, subtract(state, anchor))
    return scalar + scalar**2 / (2 * c)


def check():
    directions = [(Q(-1), Q(0)), (Q(1), Q(0))]
    directions.extend(unit_circle(Q(n, 8)) for n in range(-40, 41))
    directions = sorted(set(directions))
    disc = {mul(Q(radius, 8), unit_circle(Q(n, 8)))
            for n in range(-40, 41) for radius in range(9)}
    disc.update({(Q(1), Q(0)), (Q(-1), Q(0))})
    cut_scenarios = [(Q(0), Q(1)), (Q(3, 5), Q(4, 5)),
                     (Q(4, 5), Q(3, 5)), (Q(5, 13), Q(12, 13))]
    count = 0
    for t, transverse in cut_scenarios:
        feasible = [point for point in disc if point[0] >= t]
        for direction in directions:
            best, witness = linear_support(direction, t, transverse)
            assert norm_sq(witness) == 1 and witness[0] >= t
            assert best == dot(direction, witness)
            assert all(dot(direction, point) <= best for point in feasible)
            for mu in (Q(0), Q(1, 5), Q(2)):
                tilted = add(direction, (mu, Q(0)))
                upper_in_direction = best + mu * t
                assert upper_in_direction <= 0 or upper_in_direction**2 <= norm_sq(tilted)
            count += 1

    t = Q(3, 5)
    transverse = Q(4, 5)
    offset = Q(-1, 2)
    axes = {}
    for axis, direction in [('aligned', (Q(1), Q(0))), ('orthogonal', (Q(0), Q(1)))]:
        low = offset - linear_support(mul(-1, direction), t, transverse)[0]
        high = offset + linear_support(direction, t, transverse)[0]
        axes[axis] = [str(low), str(high)]
    assert axes == {'aligned': ['1/10', '1/2'], 'orthogonal': ['-13/10', '3/10']}
    assert (t + offset)**2 < 2 * (1 - t)

    gradient = (Q(-1), Q(0))
    rounded_gradient = (Q(-1), Q(3, 100))
    anchor = (t, transverse)
    realized = 0
    for point in disc:
        assert norm_sq(point) <= 1
        if point[0] < t:
            continue
        span = subtract(point, anchor)
        assert dot(gradient, span) <= 0
        assert dot(rounded_gradient, span) <= Q(6, 100)
        if point[0] == t:
            continue
        c = -dot(gradient, span)
        assert quadratic(gradient, anchor, c, anchor) == 0
        optimum = quadratic(gradient, anchor, c, point)
        for rival in [(Q(-1), Q(0)), (Q(0), Q(0)), (Q(1), Q(0)), anchor]:
            scalar = dot(gradient, subtract(rival, anchor))
            remainder = (scalar + c)**2 / (2 * c)
            assert quadratic(gradient, anchor, c, rival) - optimum == remainder >= 0
        realized += 1
    assert realized > 1
    return {'support_and_attainment_cases': count, 'exact_disk_checks': len(disc),
            'strict_cap_quadratic_witnesses': realized, 'margin_intervals': axes,
            'approximate_gradient_cut_checked': True, 'generated_only': True}


if __name__ == '__main__':
    print(json.dumps(check(), sort_keys=True, indent=2))
