"""Independent exact-rational controls for the isolated two-factor update."""
from fractions import Fraction
import json


def update(t, eta, a, b):
    residual = a * b - t**2
    return a - eta * residual * b, b - eta * residual * a


def value(t, a, b):
    return (a * b - t**2)**2 / 2


def fixed_steps():
    routes = 0
    for t in (Fraction(1, 8), Fraction(1, 2), Fraction(1), Fraction(3), Fraction(12)):
        for scaled_eta in (0, Fraction(1, 20), Fraction(1, 8), Fraction(1, 4), Fraction(1, 2)):
            eta = scaled_eta / t**2
            for start in (0, Fraction(1, 32), Fraction(1, 30), Fraction(1, 8),
                          Fraction(1, 4), Fraction(1, 2), Fraction(7, 8), 1):
                start *= t
                a = b = c = start
                d = -start
                for n in range(6):
                    assert a == b and c == -d
                    assert start <= a <= t and 0 <= c <= start
                    assert t - a <= (1 - eta * start * t)**n * (t - start)
                    assert a <= (1 + eta * t**2)**n * start
                    assert c <= (1 - eta * t**2)**n * start
                    assert c * d <= 0
                    assert t - update(t, eta, a, b)[0] == (t - a) * (1 - eta * a * (t + a))
                    a, b = update(t, eta, a, b)
                    c, d = update(t, eta, c, d)
                    routes += 1
    return routes


def exhaustive_first_variation():
    samples = [Fraction(k, 5) for k in range(-5, 6)]
    t, eta = Fraction(3, 7), Fraction(3, 19)
    tested = 0
    for a in samples:
        for b in samples:
            a_next, b_next = update(t, eta, a, b)
            assert a_next**2 - b_next**2 == (a**2-b**2)*(1 - eta**2*(a*b-t**2)**2)
            for step in samples:
                assert value(t, a + step, b) - value(t, a, b) == step * (a*b-t**2)*b + (step*b)**2/2
                assert value(t, a, b + step) - value(t, a, b) == step * (a*b-t**2)*a + (step*a)**2/2
                tested += 1
    return tested


def main():
    q, start = Fraction(9, 8), Fraction(1, 2**20)
    n = 0
    while (q ** n) * start < Fraction(1, 2):
        n += 1
    assert n == 112
    print(json.dumps({'exact_rational_first_variations': exhaustive_first_variation(),
                      'exact_aligned_and_opposed_trajectory_checks': fixed_steps(),
                      'example_target_coefficient': 1, 'example_eta': '1/8',
                      'example_initial_factor': '1/1048576',
                      'lower_bound_on_steps_before_factor_can_reach_half': n,
                      'architecture_or_checkpoint_access': False}, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
