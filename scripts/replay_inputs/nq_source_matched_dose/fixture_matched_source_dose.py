"""Invented-only tests for quantized source-bank dose matching."""

import math
import unittest

import torch

from matched_source_dose import DENOMINATOR, match_dose, same_words


def bank(rows):
    return torch.tensor(rows, dtype=torch.bfloat16)


class SourceDoseFixture(unittest.TestCase):
    def test_half_ulp_tie_saturation_and_exact_endpoint(self):
        host, x, u = bank([[1.]]), bank([[1.0078125]]), bank([[1.015625]])
        half_ulp = 2 ** -8
        picked = match_dose(host, x, u, half_ulp, min_cosine=.99, atol=0)
        self.assertEqual(picked.x.lower.numerator, DENOMINATOR // 2 + 2)
        self.assertEqual(picked.x.upper.numerator, DENOMINATOR // 2 + 3)
        self.assertTrue(picked.x.same_as_host)
        self.assertEqual(picked.x.selected.numerator, 0)
        self.assertTrue(picked.x.within_range)
        self.assertEqual(picked.x.status, "zero_candidate_dose")
        self.assertEqual(picked.x.rms_row_l2, 0.)
        self.assertIsNone(picked.x.cosine_to_full_ray)
        self.assertFalse(picked.x.dose_pass)
        self.assertFalse(picked.x.angle_pass)

        saturated = match_dose(host, x, u, .02, min_cosine=.99, atol=.99)
        self.assertFalse(saturated.x.within_range)
        self.assertEqual(saturated.x.status, "target_above_endpoint")
        self.assertFalse(saturated.x.dose_pass)
        self.assertTrue(saturated.x.same_as_endpoint)
        self.assertEqual(saturated.x.selected.numerator, DENOMINATOR // 2 + 3)

        exact = match_dose(host, x, u, 2 ** -7, atol=0, min_cosine=.99)
        self.assertTrue(exact.x.same_as_endpoint)
        self.assertTrue(exact.x.dose_pass)
        self.assertTrue(exact.u.dose_pass)
        self.assertTrue(exact.candidate_words_identical)

    def test_separate_angular_gate_at_the_closest_dose(self):
        host, x, u = bank([[128, 0.]]), bank([[129, .5]]), bank([[128, -.5]])
        result = match_dose(host, x, u, .2, min_cosine=.95, rtol=.005)
        self.assertTrue(result.x.dose_pass and result.u.dose_pass)
        self.assertFalse(result.x.angle_pass)
        self.assertTrue(result.u.angle_pass)
        self.assertAlmostEqual(result.x.cosine_to_full_ray, .5 / math.sqrt(1.25))
        self.assertAlmostEqual(result.u.cosine_to_full_ray, 1.)
        self.assertFalse(result.candidate_words_identical)
        self.assertEqual(result.x.status, "bracketed")

    def test_bracket_matches_exhaustive_monotone_grid(self):
        host = bank([[.5, -.7, 2.], [1.02, -.03125, -3.]])
        x = bank([[1.5, -.85, 2.5], [.94, .125, -3.2]])
        u = bank([[-.1, -.6, 1.5], [.87, -.015625, -4.]])
        copies = tuple(t.clone() for t in (host, x, u))
        target = .17
        chosen = match_dose(host, x, u, target)
        all_alpha = torch.arange(DENOMINATOR + 1, dtype=torch.float32).view(-1, 1, 1) / DENOMINATOR
        for end, ray in zip((x, u), (chosen.x, chosen.u), strict=True):
            grid = (host.float()[None] + all_alpha * (end.float() - host.float())[None]).to(torch.bfloat16)
            norms = torch.linalg.vector_norm((grid.double() - host.double()).reshape(len(grid), -1), dim=1)
            self.assertTrue(bool((norms[1:] >= norms[:-1]).all()))
            self.assertAlmostEqual(abs(ray.selected.frobenius - target), float((norms - target).abs().min()), places=15)
            self.assertEqual(ray.selected.numerator, int((norms - target).abs().argmin()))
            self.assertEqual(ray.upper.numerator - ray.lower.numerator, 1)
            self.assertLess(ray.lower.frobenius, target)
            self.assertGreaterEqual(ray.upper.frobenius, target)
            self.assertTrue(same_words(ray.words, grid[ray.selected.numerator]))
            self.assertAlmostEqual(ray.rms_row_l2, ray.selected.frobenius / math.sqrt(2), places=15)
            self.assertIsNone(ray.dose_pass)
            self.assertIsNone(ray.angle_pass)
        for pair in zip((host, x, u), copies, strict=True):
            self.assertTrue(same_words(*pair))

    def test_word_identity_zero_and_nonfinite_cases(self):
        host = bank([[-0., 1.]])
        x = bank([[-0., 2.]])
        different_zero = bank([[0., 1.]])
        self.assertTrue(torch.equal(host, different_zero))
        self.assertFalse(same_words(host, different_zero))
        exact_zero = match_dose(host, x, different_zero, 0., min_cosine=.90)
        self.assertTrue(same_words(exact_zero.x.words, host))
        self.assertTrue(same_words(exact_zero.u.words, host))
        self.assertEqual(exact_zero.x.status, "zero_target")
        self.assertIsNone(exact_zero.x.relative_error)
        self.assertFalse(exact_zero.x.angle_pass)
        self.assertFalse(exact_zero.x.fp32_endpoint_words_exact)

        still = match_dose(host, x, different_zero, 1.)
        self.assertTrue(torch.equal(still.x.words, x))
        self.assertFalse(same_words(still.x.words, x))
        self.assertTrue(still.u.same_as_host)
        self.assertFalse(still.u.same_as_endpoint)
        self.assertEqual(still.u.status, "zero_endpoint_dose")
        self.assertFalse(still.u.within_range)
        self.assertFalse(still.host_matches_u_endpoint)

        broken = match_dose(host, bank([[torch.nan, 1.]]), x, .25)
        self.assertEqual(broken.x.status, "nonfinite_endpoint")
        self.assertEqual(broken.u.status, "bracketed")
        self.assertIsNone(broken.candidate_words_identical)
        invalid_host = match_dose(bank([[torch.inf, 1.]]), x, x, .25)
        self.assertEqual(invalid_host.x.status, "nonfinite_host")
        for target, expected in ((-1., "negative_target"), (math.inf, "nonfinite_target"), (math.nan, "nonfinite_target")):
            self.assertEqual(match_dose(host, x, x, target).x.status, expected)

    def test_fp32_limit_and_invalid_layout(self):
        huge = float(torch.finfo(torch.bfloat16).max)
        extreme = match_dose(bank([[-huge]]), bank([[huge]]), bank([[-huge]]), 1.)
        self.assertEqual(extreme.x.status, "nonfinite_fp32_endpoint_delta")
        self.assertIsNone(extreme.x.words)
        host, x = bank([[2. ** 80]]), bank([[1.]])
        cancellation = match_dose(host, x, host, 1.)
        self.assertEqual(cancellation.x.status, "fp32_endpoint_reconstruction_mismatch")
        self.assertFalse(cancellation.x.fp32_endpoint_words_exact)
        with self.assertRaisesRegex(ValueError, "BF16"):
            match_dose(host.float(), x, x, 1.)
        with self.assertRaisesRegex(ValueError, "shape"):
            match_dose(host, bank([[1., 2.]]), x, 1.)
        with self.assertRaisesRegex(ValueError, "cosine"):
            match_dose(host, x, x, 1., min_cosine=2.)

    def test_noncontiguous_bank_and_repeatability(self):
        host = bank([[1., 2., 3.], [4., 5., 6.]]).T
        x = host + bank([[.25], [.125], [-.25]])
        u = host - bank([[.25], [.125], [-.25]])
        first = match_dose(host, x, u, .1, atol=.01, min_cosine=.97)
        replay = match_dose(host, x, u, .1, atol=.01, min_cosine=.97)
        self.assertFalse(host.is_contiguous())
        for initial, duplicate in zip((first.x, first.u), (replay.x, replay.u), strict=True):
            self.assertEqual(initial.selected, duplicate.selected)
            self.assertTrue(same_words(initial.words, duplicate.words))
            self.assertEqual(initial.words.shape, host.shape)
            self.assertEqual(initial.words.dtype, torch.bfloat16)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
