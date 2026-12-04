"""Small deterministic checks on the worked examples in ANALYSIS.md."""

from fractions import Fraction
from itertools import product
from math import erfc, exp, isclose, log, sqrt


def phi_cdf(z):
    return erfc(-z / sqrt(2)) / 2


def toy_rate(gain):
    return (phi_cdf(2 * gain) + phi_cdf(-gain)) / 2


def check():
    signed = tuple(Fraction(i, 3) for i in range(-4, 5))
    gains = (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(2))
    for stock, gain, left, right in product(signed, gains, signed, signed):
        explicit = stock + gain * left > 0 and stock + gain * right > 0
        assert explicit == (stock > -gain * min(left, right))
    maximum = sqrt(2 * log(2) / 3)
    assert toy_rate(0) == .5 and toy_rate(.2) < toy_rate(maximum) > toy_rate(1.2)
    assert isclose(toy_rate(maximum), .5806686422086922, abs_tol=1e-15)
    margins = (-1, -.12, 0, .07, 1, 2)
    limit = sum((h > 0) + .5 * (h == 0) for h in margins) / len(margins)
    for gain, cutoff in product((.25, 1, 5, 12), (.05, .1, .15, 1)):
        small = sum(0 < abs(h) <= cutoff for h in margins) / len(margins)
        large = sum(abs(h) > cutoff for h in margins) / len(margins)
        observed = sum(phi_cdf(gain * h) for h in margins) / len(margins)
        bound = (small + exp(-(gain * cutoff)**2 / 2) * large) / 2
        assert abs(limit - observed) <= bound


if __name__ == "__main__":
    check()
    print("Exact layout thresholds and Gaussian worked examples passed.")
