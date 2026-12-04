"""Generated-only controls for registered factor angle and mass decomposition."""

import unittest

import torch

from factor_angle_mass import (
    SEEDS, decompose, descriptive_dominance, factor_coordinates, fields_summary,
)


DTYPE = torch.float64
TEACHER = torch.tensor([1., 0.], dtype=DTYPE)


def factors(left, right):
    return tuple(torch.tensor(data, dtype=DTYPE) for data in (left, right))


def coords(left, right):
    return factor_coordinates(left, right, TEACHER, TEACHER)


class AngleMassTests(unittest.TestCase):
    def test_mass_only_and_global_scale(self):
        left, right = factors([[1., 0.], [0., 1.]], [[1., 0.], [1., 0.]])
        learn_left = torch.tensor([[3., 0.], [0., 1.]], dtype=DTYPE)
        baseline, changed = coords(left, right), coords(learn_left, right)
        result = decompose(baseline, changed)
        self.assertEqual(result["frozen_norm_frozen_direction"], 8.)
        self.assertEqual(result["learned_norm_learned_direction"], 14.4)
        self.assertEqual(result["angular_direction"], 0.)
        self.assertEqual(result["unit_weight_direction_change"], 0.)
        self.assertAlmostEqual(result["relative_norm_mass"], 6.4)
        scaled = decompose(coords(left * 4, right), coords(learn_left * 8, right))
        self.assertEqual(result, scaled)

    def test_angle_only(self):
        left, right = factors([[0., 1.], [0., 1.]], [[1., 0.], [1., 0.]])
        learn_left = torch.tensor([[1., 0.], [0., 1.]], dtype=DTYPE)
        out = decompose(coords(left, right), coords(learn_left, right))
        self.assertEqual(out["frozen_norm_frozen_direction"], 0.)
        self.assertEqual(out["learned_norm_learned_direction"], 8.)
        self.assertEqual(out["angular_direction"], 8.)
        self.assertEqual(out["unit_weight_direction_change"], 8.)
        self.assertEqual(out["relative_norm_mass"], 0.)

    def test_reciprocal_gauge_and_common_permutation(self):
        left, right = factors([[1., 2.], [1., 4.], [2., 1.]], [[2., 1.], [0., -1.], [3., -4.]])
        next_left, next_right = factors([[1., 3.], [1., 1.], [-2., 3.]], [[1., 1.], [2., 1.], [-3., 5.]])
        stable = decompose(coords(left, right), coords(next_left, next_right))
        scale = torch.tensor([[2.], [-4.], [.25]], dtype=DTYPE)
        reciprocal = decompose(coords(left * scale, right / scale),
                                coords(next_left / scale, next_right * scale))
        common = torch.tensor([2, 0, 1])
        permuted = decompose(coords(left[common], right[common]), coords(next_left[common], next_right[common]))
        self.assertEqual(reciprocal, stable)
        for k, val in stable.items():
            self.assertAlmostEqual(permuted[k], val, places=14)
        independently_reordered = decompose(coords(left, right), coords(next_left[common], next_right[common]))
        self.assertAlmostEqual(independently_reordered["endpoint_change"], stable["endpoint_change"])
        self.assertNotAlmostEqual(independently_reordered["angular_direction"], stable["angular_direction"])

    def test_cross_paths_and_order_interaction(self):
        frozen = (torch.tensor([1., 3.], dtype=DTYPE), torch.tensor([.25, 0.], dtype=DTYPE))
        learned = (torch.tensor([3., 1.], dtype=DTYPE), torch.tensor([1., .5], dtype=DTYPE))
        out = decompose(frozen, learned)
        for key, expected in {"frozen_norm_frozen_direction": 1., "frozen_norm_learned_direction": 10.,
                              "learned_norm_frozen_direction": 3., "learned_norm_learned_direction": 14.,
                              "angular_direction": 10., "relative_norm_mass": 3.,
                              "path_interaction": 2., "endpoint_change": 13.}.items():
            self.assertEqual(out[key], expected)

    def test_frozen_descriptive_rule(self):
        def classify(rows):
            cases = dict(zip(SEEDS, [{"angular_direction": a, "relative_norm_mass": n,
                                      "endpoint_change": a + n} for a, n in rows], strict=True))
            return descriptive_dominance(cases, fields_summary(cases))["classification"]
        self.assertEqual(classify([(5., 1.)] * 10 + [(.1, .2)] * 2), "angular_direction")
        self.assertEqual(classify([(5., 1.)] * 9 + [(.1, .2)] * 3), "no_descriptive_dominance")
        self.assertEqual(classify([(2., 4.)] * 12), "relative_norm_mass")
        self.assertEqual(classify([(4., -7.)] * 12), "no_descriptive_dominance")

    def test_undefined_zero_mass_and_nonfinite(self):
        l, r = factors([[1., 0.], [0., 0.]], [[1., 0.], [1., 0.]])
        with self.assertRaisesRegex(ValueError, "zero or nonfinite"):
            coords(l, r)
        l[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite CPU"):
            coords(l, r)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
