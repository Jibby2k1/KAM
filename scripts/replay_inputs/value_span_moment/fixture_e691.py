#!/usr/bin/env python3
"""Independent exact rational checks for the value-span moment theorem."""
from fractions import Fraction as F
from itertools import combinations, product
import json


def expectation(weights, bank):
    return tuple(sum((p * point[j] for p, point in zip(weights, bank, strict=True)), F(0))
                 for j in range(len(bank[0])))


def exponential_row(bank, ratios, base):
    unnorm = []
    for mass, point in zip(base, bank, strict=True):
        value = F(mass)
        for rate, exponent in zip(ratios, point, strict=True):
            value *= rate ** exponent
        unnorm.append(value)
    partition = sum(unnorm)
    return tuple(item / partition for item in unnorm)


def line_panel():
    bank = ((0,), (1,), (2,))
    null = (1, -2, 1)
    cases = 0
    for ratios in ((F(1, 3),), (F(1),), (F(5, 2),)):
        for base in product((1, 2, 4), repeat=3):
            q = exponential_row(bank, ratios, base)
            step = min(q) / 4
            for sign in [-1, 1]:
                p = tuple(value + sign * step * direction for value, direction in zip(q, null, strict=True))
                assert all(x > 0 for x in p)
                assert sum(p) == sum(q) == 1 and p != q
                assert expectation(p, bank) == expectation(q, bank)
                assert F(0) < expectation(q, bank)[0] < F(2)
                cases += 1
    return cases


def square_panel():
    bank = ((0, 0), (0, 1), (1, 0), (1, 1))
    null = (1, -1, -1, 1)
    cases = 0
    covariance_checks = 0
    for ratios in product((F(1, 2), F(1), F(3)), repeat=2):
        for base in product((1, 2), repeat=4):
            q = exponential_row(bank, ratios, base)
            p = tuple(value + min(q) / 2 * d for value, d in zip(q, null, strict=True))
            assert min(p) > 0 and sum(p) == 1 and p != q
            assert expectation(p, bank) == expectation(q, bank)
            for u in product(range(-2, 3), repeat=2):
                if u == (0, 0):
                    continue
                projections = [sum(x * a for x, a in zip(point, u, strict=True)) for point in bank]
                center = sum(x * s for x, s in zip(q, projections, strict=True))
                assert min(projections) < center < max(projections)
                direct = sum(x * (s - center)**2 for x, s in zip(q, projections, strict=True))
                pairs = sum(q[i] * q[j] * (projections[i] - projections[j])**2
                            for i, j in combinations(range(len(bank)), 2))
                assert direct == pairs > 0
                covariance_checks += 1
            cases += 1
    return cases, covariance_checks


def masked_panel():
    bank = ((0, 0), (0, 1), (1, 0), (1, 1))
    projection = tuple(x + 2 * y for x, y in bank)
    assert len(set(projection)) == len(bank)
    cases = 0
    for i, j in combinations(range(len(bank)), 2):
        slope_gap = projection[j] - projection[i]
        for numerator in range(1, 8):
            p = (F(numerator, 8), F(8 - numerator, 8))
            for raised_b in ((1, 1), (1, 3), (5, 2)):
                delta = (p[1] / p[0]) * F(raised_b[0], raised_b[1])
                # The real query is log(delta)/slope_gap; the odds proof stays rational.
                assert slope_gap != 0 and delta > 0
                rebuilt = (F(raised_b[0]), F(raised_b[1]) * delta)
                q = tuple(value / sum(rebuilt) for value in rebuilt)
                assert p == q
                assert expectation(q, (bank[i], bank[j])) == expectation(p, (bank[i], bank[j]))
                cases += 1
    return cases


def witness():
    scalar = ((0,), (1,), (2,))
    p = (F(3, 140), F(74, 140), F(63, 140))
    q = exponential_row(scalar, (F(2),), (1, 1, 1))
    mu = expectation(p, scalar) == expectation(q, scalar)
    assert mu and sum(p) == sum(q) == 1 and min(p) > 0 and min(q) > 0
    assert expectation(p, scalar) == (F(10, 7),)
    assert max(range(3), key=p.__getitem__) == 1
    assert max(range(3), key=q.__getitem__) == 2
    return {"value": "10/7", "strict_winners_distinct": True,
            "source_probabilities": tuple(map(str, p)), "shared_width_one_probabilities": tuple(map(str, q))}


if __name__ == "__main__":
    square, cov = square_panel()
    print(json.dumps({"generated_only": True, "exact_scalar_moment_fixtures": line_panel(),
                      "exact_square_moment_fixtures": square, "positive_covariance_checks": cov,
                      "fixed_shared_scalar_mask_fixtures": masked_panel(), "strict_winner_witness": witness()},
                     indent=2, sort_keys=True))
