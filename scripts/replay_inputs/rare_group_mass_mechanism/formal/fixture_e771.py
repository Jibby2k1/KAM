"""Rational finite-row checks for group mass, conditional values, and tilted odds."""

from fractions import Fraction as F
from itertools import combinations, product
import json


def add(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def subtract(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def scale(c, value):
    return tuple(c * component for component in value)


def write(mass, inside, outside):
    return add(scale(mass, inside), scale(1 - mass, outside))


def measured_read(weights, payloads):
    return tuple(sum(w * x for w, x in zip(weights, component, strict=True))
                 for component in zip(*payloads, strict=True))


def condition(weights, values, slots):
    mass = sum(weights[i] for i in slots)
    return measured_read(tuple(weights[i] / mass for i in slots),
                         tuple(values[i] for i in slots))


def main():
    stock = (F(1, 100), F(3, 100), F(27, 100), F(69, 100))
    values = ((F(-2), F(3)), (F(4), F(1)), (F(3), F(-2)), (F(0), F(2)))
    factor_choices = (F(1, 4), F(1), F(4))
    stock_read = measured_read(stock, values)
    cases = 0
    zero_mass_change = 0
    max_increase = F(0)
    for factors in product(factor_choices, repeat=len(stock)):
        issued = tuple(w * e for w, e in zip(stock, factors, strict=True))
        edit = tuple(v / sum(issued) for v in issued)
        edit_read = measured_read(edit, values)
        for size in range(1, len(stock)):
            for inside in combinations(range(len(stock)), size):
                outside = tuple(i for i in range(len(stock)) if i not in inside)
                p = sum(stock[i] for i in inside)
                q = sum(edit[i] for i in inside)
                stock_in = condition(stock, values, inside)
                stock_out = condition(stock, values, outside)
                edit_in = condition(edit, values, inside)
                edit_out = condition(edit, values, outside)
                z_in = sum(issued[i] for i in inside) / p
                z_out = sum(issued[i] for i in outside) / (1 - p)
                assert (q / (1 - q)) == (p / (1 - p)) * (z_in / z_out)
                assert (q > p) == (z_in > z_out)
                assert q - p == p * (1 - p) * (z_in - z_out) / (p * z_in + (1 - p) * z_out)
                pin_delta = scale(q - p, subtract(edit_in, edit_out))
                assert subtract(edit_read, write(p, edit_in, edit_out)) == pin_delta
                within_delta = add(scale(p, subtract(edit_in, stock_in)),
                                   scale(1 - p, subtract(edit_out, stock_out)))
                assert subtract(edit_read, stock_read) == add(within_delta, pin_delta)
                assert subtract(pin_delta, scale(q - p, subtract(stock_in, stock_out))) == scale(
                    q - p, subtract(subtract(edit_in, edit_out), subtract(stock_in, stock_out)))
                if q == p:
                    assert pin_delta == (0, 0)
                    zero_mass_change += 1
                max_increase = max(max_increase, q - p)
                cases += 1
    assert cases == 1134 and max_increase > 0
    print(json.dumps({"partition_tilt_cases": cases, "zero_mass_change_cases": zero_mass_change,
                      "odds_multiplication_exact": True, "fixed_payloads": 4},
                     sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
