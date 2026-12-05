from unittest import TestCase, main

import torch

from protected_direction import BANDS, build_directions, native_weight_covector


class ProtectedDirectionTest(TestCase):
    def setUp(self):
        self.parent = torch.zeros((4, 1), dtype=torch.float64)
        self.parent[0] = 1.
        self.covectors = torch.tensor([[[9.], [10.], [2.], [0.]]]*4, dtype=torch.float64)
        self.nuisance = torch.tensor([[[7.], [2.], [0.], [0.]], [[2.], [-1.], [0.], [0.]]]*2,
                                     dtype=torch.float64)
        self.bands = tuple(BANDS) * 2

    def test_exact_ideal_effect_and_matched_sham(self):
        result = build_directions(self.covectors, self.nuisance, self.parent, self.bands,
                                  seed=17921, require_rows=(2, 2))
        self.assertEqual(result.summary["nuisance_rank"], 1)
        self.assertAlmostEqual(result.protected[2, 0].item(), -1.)
        self.assertAlmostEqual(result.summary["norm_retained_after_projection"], 2. / (104. ** .5))
        ideal = result.summary["present_relative_ideal_decrease"]
        self.assertAlmostEqual(ideal["full"], 1.)
        self.assertAlmostEqual(ideal["protected"], ideal["sham"])
        self.assertLess(result.summary["removed_normalized_slope_max_absolute"]["protected"], 1e-10)
        self.assertGreater(result.summary["removed_normalized_slope_max_absolute"]["full"], .9)
        self.assertGreater(torch.linalg.vector_norm(result.protected-result.sham).item(), .01)

    def test_reproducible_same_design(self):
        first = build_directions(self.covectors, self.nuisance, self.parent, self.bands,
                                 seed=7, require_rows=(2, 2))
        second = build_directions(self.covectors, self.nuisance, self.parent, self.bands,
                                  seed=7, require_rows=(2, 2))
        torch.testing.assert_close(first.sham, second.sham, atol=0., rtol=0.)

    def test_native_outer_sum_across_chunk_boundary(self):
        features = torch.zeros((513, 64), dtype=torch.bfloat16)
        covectors = torch.zeros((513, 4096), dtype=torch.bfloat16)
        features[0, 3], features[-1, 3], features[-1, 7] = 2., -3., 4.
        covectors[0, 1], covectors[-1, 1], covectors[-1, 15] = .5, 2., -1.
        actual = native_weight_covector(features, covectors)
        expected = torch.zeros((4096, 64), dtype=torch.float64)
        expected[1, 3], expected[1, 7] = -5., 8.
        expected[15, 3], expected[15, 7] = 3., -4.
        torch.testing.assert_close(actual, expected, atol=0., rtol=0.)

    def test_unresolved_direction_stops(self):
        degenerate = self.covectors.clone()
        degenerate[:, 2, 0] = 0.
        with self.assertRaisesRegex(ValueError, "unresolved"):
            build_directions(degenerate, self.nuisance, self.parent, self.bands, seed=7, require_rows=(2, 2))

    def test_insufficient_removed_rows_stops(self):
        empty_band = self.nuisance.clone()
        empty_band[::2, 1, 0] = 0.
        with self.assertRaisesRegex(ValueError, "insufficient"):
            build_directions(self.covectors, empty_band, self.parent, self.bands, seed=7, require_rows=(2, 2))


if __name__ == "__main__":
    main()
