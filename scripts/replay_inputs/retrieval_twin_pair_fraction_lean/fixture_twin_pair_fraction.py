#!/usr/bin/env python3
"""Independently enumerate bounded, synthetic cases using exact arithmetic."""

from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from math import comb, factorial
import json


def endpoint(scores, p):
    left, right = scores[:p], scores[p:]
    comparisons = [a - b for a, b in product(left, right)]
    return (
        sum(d > 0 for d in comparisons),
        sum(d < 0 for d in comparisons),
        sum(d == 0 for d in comparisons),
        min(left) > max(right),
        min(right) > max(left),
    )


def check_score_fields():
    checked = Counter()
    for p, q in product(range(1, 4), repeat=2):
        m = p * q
        limit = 1 - Fraction(1, 2 * m)
        endpoints = [endpoint(s, p) for s in product(range(3), repeat=p + q)]
        for first in endpoints:
            l, r, ties, strict_left, strict_right = first
            assert l + r + ties == m
            assert not (strict_left and strict_right)
            assert Fraction(l + r, 2 * m) == (1 - Fraction(ties, m)) / 2
            checked['identical_fields'] += 1
            if not ties:
                checked['tie_free_identical_fields'] += 1
            for second in endpoints:
                fraction = Fraction(l + second[1], 2 * m)
                strict = strict_left and second[4]
                assert (fraction == 1) == strict
                checked['field_pairs'] += 1
                if not strict:
                    assert 0 <= fraction <= limit
                    checked['failed_field_pairs'] += 1
                    if fraction == limit:
                        checked['bound_attaining_field_pairs'] += 1
                else:
                    checked['strict_field_pairs'] += 1
    return dict(checked)


def from_order(order):
    scores = [None] * len(order)
    for pos, label in enumerate(order):
        scores[label] = len(order) - pos
    return scores


def check_boundary_swaps():
    checked = 0
    for p, q in product(range(1, 9), repeat=2):
        left_first = list(range(p + q))
        right_first = left_first[p:] + left_first[:p]
        swapped = left_first.copy()
        swapped[p - 1], swapped[p] = swapped[p], swapped[p - 1]
        a, b = from_order(left_first), from_order(swapped)
        assert a[p - 1] - a[p] == 1
        assert [i for i in range(p + q) if a[i] != b[i]] == [p - 1, p]
        first, second = endpoint(b, p), endpoint(from_order(right_first), p)
        assert first[:3] == (p * q - 1, 1, 0)
        assert first[3] is False and second[4] is True
        assert Fraction(first[0] + second[1], 2 * p * q) == 1 - Fraction(1, 2 * p * q)
        checked += 1
    return {'checked_positive_arity_shapes': checked}


def check_labeled_orders():
    checked = Counter()
    for p, q in product(range(5), repeat=2):
        masks = Counter()
        left_success = right_success = 0
        for order in permutations(range(p + q)):
            masks[tuple(j for j, label in enumerate(order) if label < p)] += 1
            left_success += all(label < p for label in order[:p])
            right_success += all(label >= p for label in order[:q])
            checked['labeled_orders'] += 1
        assert len(masks) == comb(p + q, p)
        assert set(masks.values()) == {factorial(p) * factorial(q)}
        assert left_success == right_success == factorial(p) * factorial(q)
        ratio = Fraction(left_success * right_success, factorial(p + q) ** 2)
        assert ratio == Fraction(1, comb(p + q, p) ** 2)
        checked['arity_shapes'] += 1
        checked['occupancy_patterns'] += len(masks)
    return dict(checked)


if __name__ == '__main__':
    checked = {
        'study': 'kam-e442-native-twin-pair-fraction-lean-v1',
        'generated_only': True,
        'score_fields': check_score_fields(),
        'adjacent_swaps': check_boundary_swaps(),
        'uniform_labeled_orders': check_labeled_orders(),
    }
    print(json.dumps(checked, indent=2, sort_keys=True))
