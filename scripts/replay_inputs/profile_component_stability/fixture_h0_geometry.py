"""Invented matrices only. Check labelled connectivity, arithmetic, ties and invalid inputs."""
from fractions import Fraction
import json
import math
import unittest

import numpy as np

import h0_geometry as h0


def line(coordinates):
    point = np.asarray(coordinates, dtype=np.float64)
    return np.abs(point[:, None] - point[None, :])


def brute_thresholds(matrix):
    """Reference by breadth-first search on every represented edge threshold."""
    n = len(matrix)
    result = np.full(matrix.shape, np.inf, dtype=np.float64)
    for radius in np.unique(matrix):
        neighbors = matrix <= radius
        for root in range(n):
            marked, queue = {root}, [root]
            while queue:
                node = queue.pop()
                for next_node in np.flatnonzero(neighbors[node]):
                    if next_node not in marked:
                        marked.add(next_node)
                        queue.append(next_node)
            indices = sorted(marked)
            result[root, indices] = np.minimum(result[root, indices], radius)
    return result


class GeometryFixture(unittest.TestCase):
    def test_two_groups_known_merges_and_labelled_drift(self):
        early = line([0, 1, 8, 10])
        late = line([0, 2, 7, 10])
        first = h0.kruskal(early)
        second = h0.kruskal(late)
        self.assertEqual(first.radii, (1., 2., 7.))
        self.assertEqual(second.radii, (2., 3., 5.))
        self.assertEqual(first.thresholds[0, 3], 7.)
        self.assertEqual(second.thresholds[0, 3], 5.)
        result = h0.analyze(early, late, 1.)
        radii = result["merge_radii"]
        self.assertEqual(radii["integrated_absolute_component_count_difference_exact"], {"numerator": 4, "denominator": 1})
        self.assertEqual(radii["late_sum_normalizer"], 10.)
        self.assertEqual(radii["normalized_ordered_l1"], .4)
        self.assertEqual(radii["signed_last_merger_change"], -2.)
        self.assertEqual(radii["max_absolute_ordered_drift"], 2.)
        self.assertEqual(result["uniform_edge_bound"]["max_absolute_distance_change"], 2.)
        self.assertAlmostEqual(result["labelled_connections"]["absolute_rms_drift"], math.sqrt(3.))
        self.assertTrue(all(result["independent_parity"].values()))
        self.assertEqual(set(result["labelled_connections"]), {"absolute_rms_drift", "max_absolute_drift"})
        json.dumps(result, allow_nan=False)

    def test_label_swap_can_preserve_old_ordered_barcode(self):
        old = line([0, 1, 6, 8])
        relabel = (0, 2, 1, 3)
        late = old[np.ix_(relabel, relabel)]
        report = h0.analyze(old, late, 1.)
        self.assertEqual(report["merge_radii"]["normalized_ordered_l1"], 0.)
        self.assertGreater(report["labelled_connections"]["absolute_rms_drift"], 0.)
        common = h0.analyze(old, 1.5 * old, 1.5)
        self.assertEqual(common["merge_radii"]["normalized_ordered_l1"], 0.)
        self.assertEqual(common["uniform_edge_bound"]["max_absolute_distance_change"], 0.)
        self.assertEqual(common["labelled_connections"]["absolute_rms_drift"], 0.)

    def test_equal_weights_duplicates_zero_denominator(self):
        tie = np.ones((6, 6), dtype=np.float64) - np.eye(6)
        zeros = np.zeros((6, 6), dtype=np.float64)
        self.assertEqual(h0.kruskal(tie).radii, (1.,)*5)
        self.assertEqual(h0.kruskal(zeros).radii, (0.,)*5)
        cases = ((zeros, zeros, 0.), (tie, zeros, 5.))
        for early, late, expected in cases:
            result = h0.analyze(early, late, 1.)["merge_radii"]
            self.assertIsNone(result["normalized_ordered_l1"])
            self.assertIsNone(result["normalized_ordered_l1_exact"])
            self.assertEqual(result["normalization_status"], "undefined_zero_late_radius_sum")
            self.assertEqual(result["ordered_l1"], expected)
        self.assertEqual(h0.analyze(zeros, tie, 1.)["merge_radii"]["normalized_ordered_l1"], 1.)
        duplicates = line([0, 0, 2, 2, 5, 5])
        self.assertEqual(h0.kruskal(duplicates).radii, (0., 0., 0., 2., 3.))
        np.testing.assert_array_equal(h0.floyd_minimax(duplicates), brute_thresholds(duplicates))

    def test_independent_matrices_rational_integral_and_nonmetric_weights(self):
        rng = np.random.Generator(np.random.PCG64(1203))
        for n in (2, 3, 6, 9):
            for _ in range(5):
                a = np.triu(rng.integers(0, 8, size=(n, n), dtype=np.int64), 1).astype(np.float64) / 10.
                b = np.triu(rng.integers(0, 8, size=(n, n), dtype=np.int64), 1).astype(np.float64) / 10.
                a, b = a + a.T, b + b.T
                for matrix in (a, b):
                    observed = brute_thresholds(matrix)
                    np.testing.assert_array_equal(h0.floyd_minimax(matrix), observed)
                    np.testing.assert_array_equal(h0.kruskal(matrix).thresholds, observed)
                    self.assertEqual(h0.deaths_from_labels(observed), h0.kruskal(matrix).radii)
                report = h0.analyze(a, b, 1.1)
                certificate = report["uniform_edge_bound"]
                bound = Fraction(**certificate["bound_exact"])
                self.assertLessEqual(Fraction(**certificate["max_ordered_drift_exact"]), bound)
                self.assertLessEqual(Fraction(**certificate["max_labelled_drift_exact"]), bound)
                self.assertTrue(all(report["independent_parity"].values()))
        measured = h0.component_count_integral((.1, .2, .2), (.3, .3, .4))
        expected = sum(map(Fraction.from_float, (.3, .3, .4))) - sum(map(Fraction.from_float, (.1, .2, .2)))
        self.assertEqual(measured, expected)
        self.assertNotEqual(measured, Fraction(1, 2))  # The supplied binary64 words define the exact measure.

    def test_invalid_dimensions_edges_and_scales_fail_closed(self):
        arr = line([0, 1, 2])
        for matrix, pattern in ((np.zeros((1, 1)), "at least two"), (np.ones((2, 3)), "square"),
                                (arr.astype(np.float32), "binary64"), (arr + np.eye(3), "zero diagonal"),
                                (-arr, "nonnegative"), (np.triu(arr), "exactly symmetric")):
            with self.assertRaisesRegex(ValueError, pattern):
                h0.analyze(matrix, arr, 1.)
        disconnected = arr.copy()
        disconnected[0, 1:] = disconnected[1:, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "disconnected or missing edges"):
            h0.analyze(disconnected, arr, 1.)
        with self.assertRaisesRegex(ValueError, "same complete vertex roster"):
            h0.analyze(line([0, 1]), arr, 1.)
        for scale in (0., -1., np.inf, np.nan, True):
            with self.assertRaisesRegex(ValueError, "positive and finite"):
                h0.analyze(arr, arr, scale)
        maximal = float(np.finfo(np.float64).max)
        below = float(np.nextafter(0., 1.))
        with self.assertRaisesRegex(ValueError, "complete finite"):
            h0.analyze(line([0, maximal]), line([0, 1]), 2.)
        extreme = h0.analyze(line([0, maximal]), line([0, below]), 1.)["merge_radii"]
        self.assertEqual(extreme["normalization_status"], "defined_exact_outside_binary64")
        self.assertIsNone(extreme["normalized_ordered_l1"])
        self.assertGreater(Fraction(**extreme["normalized_ordered_l1_exact"]), 1)


if __name__ == "__main__":
    unittest.main()
