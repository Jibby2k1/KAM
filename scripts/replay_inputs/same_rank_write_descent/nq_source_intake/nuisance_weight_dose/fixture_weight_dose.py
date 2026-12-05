from unittest import TestCase, main

import torch

from weight_dose import calibrate_weight, smallest_common_radius


class FiniteWeightFixture(TestCase):
    def setUp(self):
        self.stock = torch.zeros((8, 4), dtype=torch.bfloat16)
        self.stock[0, 0] = .5
        coordinate = torch.eye(32, dtype=torch.float64)
        self.rays = {name: coordinate[i].reshape(8, 4)
                     for i, name in enumerate(("full", "protected", "sham"))}

    def test_calibrated_common_words(self):
        words, summary = calibrate_weight(self.stock, self.rays)
        self.assertEqual(len(words), 6)
        self.assertLess(summary["joint_frobenius_spread"], .0025)
        for key, details in summary["by_signed_ray"].items():
            self.assertLessEqual(abs(details["frobenius"] - .05), .0025)
            self.assertAlmostEqual(details["cosine_to_ideal"], 1.)
            self.assertFalse(torch.equal(words[key].view(torch.int16), self.stock.view(torch.int16)))
        self.assertEqual(summary["by_signed_ray"]["full-plus"]["frobenius"], .05078125)
        self.assertEqual(torch.count_nonzero(self.stock).item(), 1)

    def test_global_first_radius(self):
        target, words, diagnostics = smallest_common_radius({"generated": (self.stock, self.rays)})
        self.assertEqual(target, .05)
        self.assertEqual(set(diagnostics), {"0.05"})
        self.assertEqual(len(words["generated"]), 6)

    def test_dose_does_not_override_alignment(self):
        self.rays["sham"] = .6 * self.rays["full"] + .8 * self.rays["sham"]
        with self.assertRaisesRegex(ValueError, "present-objective alignment"):
            calibrate_weight(self.stock, self.rays)

    def test_reject_identical_rays(self):
        self.rays["sham"] = self.rays["protected"].clone()
        with self.assertRaisesRegex(ValueError, "collapse"):
            calibrate_weight(self.stock, self.rays)


if __name__ == "__main__":
    main()
