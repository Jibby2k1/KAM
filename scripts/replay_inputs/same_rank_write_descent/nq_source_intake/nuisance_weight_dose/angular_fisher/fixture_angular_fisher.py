"""Numerical cases for the global minimum and its two-coordinate certificate."""
import unittest

import numpy as np

from angular_fisher import choose_in_nominal_span, circle_minimum, same_angle_minimum


class Fixture(unittest.TestCase):
    def test_flat_and_hard_eigenspace(self):
        flat = circle_minimum(np.zeros((2, 2)), np.zeros(2))
        self.assertEqual(flat.cost, 0.)
        self.assertEqual(flat.numerical_gap_bound, 0.)
        hard = circle_minimum(np.diag([1., 5.]), [0., 1.])
        self.assertAlmostEqual(hard.coordinates[1], -.25)
        self.assertAlmostEqual(hard.coordinates[0] ** 2, 15. / 16.)
        self.assertLess(hard.numerical_gap_bound, 1e-12)

    def test_spectral_and_fixed_angle(self):
        angles = np.linspace(0., 2 * np.pi, 2**15, endpoint=False)
        dense = np.column_stack((np.cos(angles), np.sin(angles)))
        rng = np.random.default_rng(61197)
        for _ in range(30):
            source = rng.normal(size=(3, 3))
            fisher = source.T @ source
            fraction = rng.uniform(.05, .98)
            result, cost, audit = same_angle_minimum(fisher, fraction)
            self.assertAlmostEqual(result[0], fraction)
            self.assertAlmostEqual(np.linalg.norm(result), 1.)
            candidates = np.column_stack((np.full(len(dense), fraction), np.sqrt(1-fraction*fraction) * dense))
            grid_score = np.einsum("ij,jk,ik->i", candidates, fisher, candidates).min()
            self.assertLessEqual(cost-grid_score, 1e-11)
            self.assertLess(audit.numerical_gap_bound, 1e-11)
            self.assertLess(grid_score-cost, 1e-6)

    def test_nominal_direction_coordinates(self):
        alignment = .3
        cross = np.sqrt(1. - alignment**2)
        rays = np.array([[1., alignment, alignment], [0., cross, .6 * cross], [0., 0., .8 * cross]])
        cost_matrix = np.diag([5., 3., 1.])
        gram = rays.T @ rays
        fisher = rays.T @ cost_matrix @ rays
        coefficients, cost, _ = choose_in_nominal_span(gram, fisher)
        direction = rays @ coefficients
        self.assertAlmostEqual(np.linalg.norm(direction), 1.)
        self.assertAlmostEqual(direction[0], alignment)
        self.assertAlmostEqual(cost, direction @ cost_matrix @ direction)
        self.assertLessEqual(cost, min(fisher[1, 1], fisher[2, 2]))
        with self.assertRaisesRegex(ValueError, "stable axes"):
            choose_in_nominal_span(np.ones((3, 3)), fisher)
        with self.assertRaisesRegex(ValueError, "nonzero predictive energy"):
            choose_in_nominal_span(gram, np.zeros((3, 3)))

    def test_near_repeated_and_indefinite(self):
        problem = np.array([[0., -1e6], [-1e6, 0.]])
        stationary = circle_minimum(problem, [0., 0.])
        self.assertAlmostEqual(stationary.cost, -1e6)
        self.assertAlmostEqual(stationary.shift, 1e6)
        problem = np.eye(2)
        reference = circle_minimum(problem, [0., 1.])
        np.testing.assert_allclose(reference.coordinates, [0., -1.], atol=1e-15)


if __name__ == "__main__":
    unittest.main()
