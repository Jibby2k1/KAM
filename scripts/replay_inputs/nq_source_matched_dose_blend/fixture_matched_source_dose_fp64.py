#!/usr/bin/env python3
"""Generated-only exact grids and endpoint failures for the FP64 repair."""

import math
import unittest

import torch

from matched_source_dose import same_words, match_dose as legacy_match_dose
from matched_source_dose_fp64 import DENOMINATOR, blend_words, match_dose


def bank(values):
    return torch.tensor(values, dtype=torch.bfloat16)


def brute_grid(host, endpoint):
    alpha = (torch.arange(DENOMINATOR + 1, dtype=torch.float64) / DENOMINATOR).view(-1, 1, 1)
    words = (host.double()[None] * (1. - alpha) + endpoint.double()[None] * alpha).to(torch.bfloat16)
    words[0].copy_(host)
    words[-1].copy_(endpoint)
    norm = torch.linalg.vector_norm((words.double() - host.double()).reshape(len(words), -1), dim=1)
    return words, norm


class Binary64Fixture(unittest.TestCase):
    def test_repairs_large_to_small_endpoint(self):
        endpoint = bank([[1.]])
        exact_legacy_control = legacy_match_dose(bank([[2 ** 24]]), endpoint, endpoint, .5)
        self.assertTrue(exact_legacy_control.x.fp32_endpoint_words_exact)
        for start, interior in ((-(2 ** 24), -63.), (2 ** 25, 129.)):
            with self.subTest(start=start):
                host = bank([[start]])
                target = abs(start - interior)
                old = legacy_match_dose(host, endpoint, endpoint, target)
                self.assertEqual(old.x.status, "fp32_endpoint_reconstruction_mismatch")
                exact = match_dose(host, endpoint, endpoint, target, min_cosine=.95, atol=0)
                self.assertFalse(exact.x.fp32_endpoint_words_exact)
                self.assertTrue(exact.x.dose_pass and exact.x.angle_pass)
                self.assertEqual(exact.x.selected.numerator, DENOMINATOR - 1)
                self.assertTrue(same_words(exact.x.words, bank([[interior]])))
                endpoint_result = match_dose(host, endpoint, endpoint, float(abs(start - 1)), atol=0)
                self.assertTrue(endpoint_result.x.dose_pass and endpoint_result.x.same_as_endpoint)
                self.assertEqual(endpoint_result.x.selected.numerator, DENOMINATOR)
                self.assertTrue(same_words(endpoint_result.x.words, endpoint))

    def test_finite_extremes_and_subnormal_endpoint(self):
        huge = float(torch.finfo(torch.bfloat16).max)
        host, endpoint = bank([[-huge]]), bank([[huge]])
        old = legacy_match_dose(host, endpoint, endpoint, huge)
        self.assertEqual(old.x.status, "nonfinite_fp32_endpoint_delta")
        exact = match_dose(host, endpoint, endpoint, huge, min_cosine=.95, atol=0)
        self.assertEqual(exact.x.selected.numerator, DENOMINATOR // 2)
        self.assertTrue(torch.equal(exact.x.words, bank([[0.]])))
        self.assertTrue(exact.x.dose_pass and exact.x.angle_pass)
        self.assertFalse(exact.x.fp32_endpoint_words_exact)
        small = 2. ** -133
        tiny = match_dose(bank([[0.]]), bank([[small]]), bank([[-small]]), small, min_cosine=.95, atol=0)
        self.assertTrue(tiny.x.dose_pass and tiny.u.dose_pass)
        self.assertTrue(tiny.x.angle_pass and tiny.u.angle_pass)
        self.assertTrue(tiny.x.same_as_endpoint and tiny.u.same_as_endpoint)

    def test_exhaustive_global_argmin_and_grid_ties(self):
        host = bank([[.5, -.7, 2.], [1.02, -.03125, -3.]])
        x = bank([[1.5, -.85, 2.5], [.94, .125, -3.2]])
        u = bank([[-.1, -.6, 1.5], [.87, -.015625, -4.]])
        for endpoint in (x, u):
            words, norms = brute_grid(host, endpoint)
            self.assertTrue(bool((norms[1:] >= norms[:-1]).all()))
            for target in (0., .17, .4515625, float(norms[-1]), float(norms[-1]) * 1.02):
                pick = match_dose(host, endpoint, endpoint, target).x
                errors = (norms - target).abs()
                earliest = int(errors.argmin())
                self.assertEqual(pick.selected.numerator, earliest)
                self.assertTrue(same_words(pick.words, words[earliest]))
                self.assertAlmostEqual(abs(pick.selected.frobenius - target), float(errors.min()), places=14)
                self.assertEqual(pick.within_range, target <= norms[-1])
        host, endpoint = bank([[1.]]), bank([[1. + 2 ** -7]])
        tie = match_dose(host, endpoint, endpoint, 2 ** -8)
        self.assertEqual(tie.x.selected.numerator, 0)
        self.assertGreater(tie.x.lower.numerator, 0)
        self.assertTrue(tie.x.same_as_host)

    def test_exact_endpoint_words_and_shapes(self):
        z, x = bank([[-0., 1., 2.], [0., 2., 3.]]).T, bank([[0., 2., 4.], [-0., 3., 5.]]).T
        self.assertFalse(z.is_contiguous())
        self.assertTrue(same_words(blend_words(z, x, z.double(), x.double(), 0), z))
        self.assertTrue(same_words(blend_words(z, x, z.double(), x.double(), DENOMINATOR), x))
        frames = (z.clone(), x.clone())
        one = match_dose(z, x, x, 1.)
        two = match_dose(z, x, x, 1.)
        self.assertEqual(one.x.selected, two.x.selected)
        self.assertTrue(same_words(one.x.words, two.x.words))
        self.assertTrue(one.candidate_words_identical)
        for before, after in zip(frames, (z, x), strict=True):
            self.assertTrue(same_words(before, after))
        invalid = match_dose(z, bank([[math.nan, 1., 2.], [0., 2., 3.]]).T, x, 1.)
        self.assertEqual(invalid.x.status, "nonfinite_endpoint")
        with self.assertRaisesRegex(ValueError, "same|match"):
            match_dose(z, x, x[:1], .01)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
