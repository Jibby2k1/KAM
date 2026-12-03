"""Independent exact finite weighting, logarithm algebra, and stable ranking fixture."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from math import ceil


def positive_compositions(total, length):
    if length == 1:
        if total >= 1:
            yield (total,)
        return
    for first in range(1, total - length + 2):
        for tail in positive_compositions(total - first, length - 1):
            yield (first, *tail)


def primes(num):
    factors = Counter()
    divisor = 2
    while divisor * divisor <= num:
        while num % divisor == 0:
            factors[divisor] += 1
            num //= divisor
        divisor += 1
    if num > 1:
        factors[num] += 1
    return factors


def symbolic_negative_log(p):
    """Coefficient map over formal natural-log prime atoms, with no log rounding."""
    assert p > 0
    out = primes(p.denominator)
    out.subtract(primes(p.numerator))
    return out


def formal_sum(*maps):
    acc = Counter()
    for terms in maps:
        acc.update(terms)
    return {prime: coeff for prime, coeff in acc.items() if coeff}


def log_fixtures():
    checked = 0
    for weights in product(range(1, 6), repeat=4):
        for selected in ((0,), (0, 1), (0, 1, 3), (0, 1, 2, 3)):
            total = sum(weights)
            roster = sum(weights[i] for i in selected)
            q = Q(weights[0], roster)
            r = Q(roster, total)
            p = Q(weights[0], total)
            assert q * r == p
            assert 1 - r == sum(Q(weights[i], total) for i in range(4) if i not in selected)
            assert formal_sum(symbolic_negative_log(p)) == formal_sum(
                symbolic_negative_log(q), symbolic_negative_log(r))
            checked += 1
    return checked


def integer_partitions():
    checked = 0
    for m in range(2, 7):
        for total in range(m, 18):
            attainable = set()
            mean = Q(total, m)
            for weights in positive_compositions(total, m):
                peak = max(weights)
                checked += 1
                attainable.add(peak)
                assert mean <= peak < total
                if peak == mean:
                    assert len(set(weights)) == 1
            assert attainable == set(range(ceil(mean), total - (m - 1) + 1))
    return checked


def rational_certificates():
    checked = 0
    for m in range(2, 11):
        for outside in (Q(1, 11), Q(2, 5), Q(7, 10), Q(11, 12)):
            mean = outside / m
            end = outside
            for j in range(0, 12):
                # Test arbitrary rational M within the proposed interval.
                M = mean + Q(j, 12) * (end - mean)
                values = (M,) + ((outside - M) / (m - 1),) * (m - 1)
                assert sum(values) == outside and min(values) > 0 and max(values) == M
                if j == 0:
                    assert len(set(values)) == 1 and all(value <= mean for value in values)
                else:
                    assert max(values) > mean
                    assert max((mean,) * m) < M < max((M + (outside - M) / 2,) + (
                        (outside - M) / (2 * (m - 1)),) * (m - 1))
                checked += 1
            all_zero_tail = (outside,) + (Q(0),) * (m - 1)
            assert sum(all_zero_tail) == outside == max(all_zero_tail)
            assert max((mean,) * m) == mean < outside
    return checked


def lower_id_winner(weights):
    return min(range(len(weights)), key=lambda token: (-weights[token], token))


def roster_witness():
    code = (Q(1, 5), Q(1, 10))
    truth = code[0]
    r = sum(code)
    q = truth / r
    remaining = 1 - r
    uniform = (remaining / 4,) * 4
    heavy = Q(9, 20)
    concentration = (heavy,) + ((remaining - heavy) / 3,) * 3
    vectors = code + uniform, code + concentration
    assert all(sum(v) == 1 and min(v) > 0 and v[:2] == code for v in vectors)
    assert lower_id_winner(vectors[0]) == 0 and lower_id_winner(vectors[1]) == 2
    assert q == Q(2, 3) and r == Q(3, 10) and remaining / 4 < q * r < remaining
    assert lower_id_winner((Q(1, 3), Q(1, 3), Q(1, 3))) == 0
    return {"q": str(q), "r": str(r), "p_true": str(q * r), "outside_mass": str(remaining),
            "outside_max_win": str(max(uniform)), "outside_max_loss": str(max(concentration)),
            "stable_tie_uses_smallest_id": True}


if __name__ == "__main__":
    print(json.dumps({"generated_only": True, "exact_log_decompositions": log_fixtures(),
                      "exhaustive_integer_compositions": integer_partitions(),
                      "exact_rational_witnesses": rational_certificates(),
                      "fixed_roster_example": roster_witness()}, sort_keys=True, separators=(",", ":")))
