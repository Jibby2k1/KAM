"""Generated-only exact checks for the E352 two-layout offset geometry."""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from unittest import TestCase, main


def predictions(d0, d1, offset):
    """Semantic (original-option) winners with the displayed-A tie rules."""
    return int(d0 < offset), int(d1 >= offset), int(d0 < d1)


def median_cut(values):
    values = sorted(values)
    n = len(values)
    left, right = values[(n - 1) // 2], values[n // 2]
    return (left + right) / 2, (left, right)


def half_open_capacity(intervals):
    jumps = defaultdict(int)
    for lower, upper in intervals:
        if lower < upper:
            jumps[lower] += 1
            jumps[upper] -= 1
    active = best = 0
    for endpoint in sorted(jumps):
        best = max(best, active)
        active += jumps[endpoint]
        assert active >= 0
    assert active == 0
    return best


class OffsetGeometry(TestCase):
    def test_literal_choices_interval_and_exact_midpoint(self):
        ticks = [Q(i, 4) for i in range(-4, 5)]
        checked = 0
        for d0, d1, offset, gold in product(ticks, ticks, ticks, (0, 1)):
            with self.subTest(d0=d0, d1=d1, offset=offset, gold=gold):
                first, second, pooled = predictions(d0, d1, offset)
                left, right = sorted((d0, d1))
                self.assertEqual(first == second == pooled, left < offset <= right)
                self.assertEqual(first == second == gold, pooled == gold and left < offset <= right)
                if first == second == gold:
                    self.assertEqual((d0 != offset and d1 != offset), left < offset < right)
                midpoint = (d0 + d1) / 2
                first, second, pooled = predictions(d0, d1, midpoint)
                self.assertEqual(first == second == pooled, d0 != d1)
                corrected_h = ((d0 - offset) - (d1 - offset)) / 2
                self.assertEqual(corrected_h, (d0 - d1) / 2)
                checked += 1
        self.assertEqual(checked, 1458)

    def test_exact_threshold_ties_and_thin_positive_gap(self):
        epsilon = Q(1, 2**90)
        a, b = Q(1) + epsilon, Q(1)
        self.assertEqual(predictions(a, b, (a + b) / 2), (0, 0, 0))
        self.assertEqual(predictions(a, b, b), (0, 1, 0))
        self.assertEqual(predictions(a, b, a), (0, 0, 0))
        self.assertEqual(predictions(b, a, b), (0, 1, 1))
        self.assertEqual(predictions(b, a, a), (1, 1, 1))
        self.assertEqual(predictions(a, a, a), (0, 1, 0))

    def test_even_median_offset_seal(self):
        # Synthetic donor gaps include duplicate and negative center values.
        gaps = [(Q(2), Q(4)), (Q(-3), Q(-1)), (Q(0), Q(1)), (Q(0), Q(1, 2))]
        centers = [(a + b) / 2 for a, b in gaps]
        self.assertEqual(median_cut(centers), (Q(3, 8), (Q(1, 4), Q(1, 2))))
        self.assertEqual(median_cut(centers + [Q(1)]), (Q(1, 2), (Q(1, 2), Q(1, 2))))

    def test_capacity_sweep_against_cartesian_exact_cover(self):
        points = [Q(i, 3) for i in range(-2, 3)]
        intervals = tuple((a, b) for a in points for b in points if a <= b)
        candidates = points + [(a + b) / 2 for a, b in zip(points, points[1:])]
        checked = 0
        for roster in product(intervals, repeat=3):
            brute = max(sum(a < x <= b for a, b in roster) for x in candidates)
            self.assertEqual(half_open_capacity(roster), brute)
            checked += 1
        self.assertEqual(checked, 3375)
        self.assertEqual(half_open_capacity([]), 0)
        self.assertEqual(half_open_capacity([(Q(0), Q(1)), (Q(1), Q(2))]), 1)


if __name__ == "__main__":
    main(verbosity=2)
