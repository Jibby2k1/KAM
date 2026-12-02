"""Replay anchored decay and its geometric forcing bound using exact rationals."""
from decimal import Decimal, localcontext
from fractions import Fraction
import json
from random import Random


def main():
    rng = Random(411009)
    arithmetic_checks = history_checks = 0
    for case in range(243):
        a = Fraction(case % 17, 16)
        c, s, s0, u, v = (Fraction(rng.randrange(-9, 10), rng.randrange(1, 11)) for _ in range(5))
        physical = a * c + v - u
        centered = a * (c + s - s0) + v
        moved_slope = a * s + u
        decoded = centered - (moved_slope - s0)
        assert decoded - physical == (1 - a) * s0
        assert centered - (1 - a) * s0 - (moved_slope - s0) == physical
        arithmetic_checks += 1
        path = tuple(Fraction(rng.randrange(-6, 7), 7) for _ in range(case % 19))
        radius = max(map(abs, path), default=Fraction(0))
        variable_bias = constant_bias = Fraction(0)
        for age, projection in enumerate(path, 1):
            variable_bias = a * variable_bias + (1 - a) * projection
            constant_bias = a * constant_bias + (1 - a) * radius
            bound = (1 - a**age) * radius
            assert abs(variable_bias) <= bound == constant_bias
            history_checks += 1
    damp = 1 - Fraction(3, 100000)
    exact_240 = 1 - damp**240
    with localcontext() as context:
        context.prec = 24
        decimal_240 = Decimal(exact_240.numerator) / Decimal(exact_240.denominator)
    print(json.dumps({"exact_decode_and_compensation_replays": arithmetic_checks,
                      "exact_history_prefix_replays": history_checks,
                      "single_step_injection_coefficient": "0.00003",
                      "240_step_decay_only_coefficient": str(decimal_240)}, sort_keys=True))


if __name__ == "__main__":
    main()
