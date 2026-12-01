"""Independently check rational AdamW transport and the bilinear witness."""
from fractions import Fraction as F
from itertools import product
from math import isqrt


def root(value):
    top, bottom = isqrt(value.numerator), isqrt(value.denominator)
    assert top * top == value.numerator and bottom * bottom == value.denominator
    return F(top, bottom)


def weight(w, corrected_m, corrected_v, rate, eps, decay):
    return w - rate * (decay * w + corrected_m / (root(corrected_v) + eps))


def state_at(state, g, rates, beta1, beta2, c1, c2):
    w, first, second = state
    m = beta1 * first + (1 - beta1) * g
    v = beta2 * second + (1 - beta2) * g * g
    return weight(w, m / c1, v / c2, *rates), m, v


def scaled(state, factor):
    w, m, v = state
    return factor * w, m / factor, v / (factor * factor)


def run():
    factors = (F(1, 4), F(1, 2), F(1), F(2), F(4))
    values = (F(-7, 3), F(0), F(1), F(11, 15))
    square_roots = (F(1, 4), F(1, 3), F(1), F(3))
    epsilons = (F(0), F(1, 100), F(1))
    decays = (F(0), F(1, 10), F(1))
    rate = F(1, 8)
    checks = 0
    for a, w, m, root_v, eps, decay in product(factors, values, values, square_roots, epsilons, decays):
        v = root_v * root_v
        assert weight(a*w, m/a, v/(a*a), a*rate, eps/a, decay/a) == a * weight(w, m, v, rate, eps, decay)
        if a != 1 and m:
            assert weight(a*w, m/a, v/(a*a), rate, eps, decay) / a != weight(w, m, v, rate, eps, decay)
        checks += 1
    histories = 0
    for a, first in product(factors, values):
        state = F(2), first, F(1)
        other = scaled(state, a)
        eps, decay = F(1, 100), F(1, 10)
        # Second-moment retention keeps roots rational while both corrections vary.
        for n, gradient in enumerate(values * 3, start=1):
            c1 = 1 - F(1, 2)**n
            c2 = F(1, n*n)
            step_rate = rate * F(n, 12)
            state = state_at(state, gradient, (step_rate, eps, decay), F(1, 2), F(1), c1, c2)
            other = state_at(other, gradient/a, (a*step_rate, eps/a, decay/a), F(1, 2), F(1), c1, c2)
            assert other == scaled(state, a)
            histories += 1
    a = F(4)
    left, right = (F(1), F(1), F(1)), (F(1), F(1), F(1))
    w_left, w_right = scaled(left, a), scaled(right, 1/a)
    hyperparameters = rate, F(0), F(0)
    assert weight(*left, *hyperparameters) * weight(*right, *hyperparameters) == F(49, 64)
    assert weight(*w_left, *hyperparameters) * weight(*w_right, *hyperparameters) == F(31, 64)
    assert (checks, histories) == (2880, 240)
    print(f"Verified {checks} scalar cells, {histories} exact trajectory steps, and the bilinear witness.")


if __name__ == "__main__":
    run()
