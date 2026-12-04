"""Outcome-free synthetic checks of the common-recipient physical gate."""

import json
import math
import unittest

import torch

from age_dose_planner import (
    AGES, ARMS, BANKS, DENOMINATOR, DOSES, HOSTS, MAX_NUMERATOR, _common_match, _nearest,
    _round_binary64_to_bf16, plan_age_transport,
)


def repeated(values, dtype=torch.bfloat16):
    return torch.tensor([values, values], dtype=dtype)


def fixture(early=(0.28125, 0.5), late=(0.5, 0.5)):
    base = {group: {"removed": repeated((0, 0, 0)), "sham": repeated((0, 0, 1))} for group in BANKS}
    writes = {arm: {age: {} for age in AGES} for arm in ARMS}
    for index, arm in enumerate(ARMS):
        for age, vector in zip(AGES, ((early[index], 0, 0), (0, late[index], 0)), strict=True):
            for group in BANKS:
                writes[arm][age][group] = {"removed": repeated((0, 0, 0), torch.float32),
                                             "sham": repeated(vector, torch.float32)}
    return base, writes


class TestAgeDose(unittest.TestCase):
    def test_shared_radii_exact_orientations_and_controls(self):
        base, writes = fixture()
        result = plan_age_transport(base, writes)
        self.assertTrue(result.passed, result.reason_codes)
        self.assertTrue(result.base_high_passed)
        self.assertAlmostEqual(result.targets["low"], 0.375)
        self.assertAlmostEqual(result.targets["high"], 0.5)
        self.assertAlmostEqual(result.geometry["dose_ratio"], 4 / 3)
        for group in BANKS:
            for host, sign in zip(HOSTS, (1, -1), strict=True):
                stock = base[group][host]
                for arm in ARMS:
                    for age, coordinate in zip(AGES, (0, 1), strict=True):
                        for dose in DOSES:
                            target = result.targets[dose]
                            expected = torch.zeros_like(stock)
                            expected[:, coordinate] = sign * target
                            self.assertTrue(torch.equal(result.issued[arm][age][dose][group][host] - stock, expected))
                            self.assertEqual(result.geometry["early_late_angle"][arm][group][host][dose]["cosine_error"], 0.0)
                self.assertTrue(torch.equal(result.base_full[group][host], base[group][HOSTS[1] if host == HOSTS[0] else HOSTS[0]]))
                self.assertAlmostEqual((result.base_high[group][host] - stock)[0, 2].item(), sign * 0.5)
        self.assertEqual(result.geometry["symmetric_spread_by_dose"], {"low": 0.0, "high": 0.0})
        json.dumps(result.geometry, allow_nan=False)

    def test_direct_binary64_positive_negative_ties_and_subnormals(self):
        halfway, epsilon = 1 + 2**-8, 2**-40
        tiny = 2**-134
        inputs = torch.tensor([halfway - epsilon, halfway, halfway + epsilon, -halfway - epsilon,
                               -halfway, -halfway + epsilon, 1 + 3 * 2**-8,
                               tiny - 2**-160, tiny, tiny + 2**-160, -0.0], dtype=torch.float64)
        expected = torch.tensor([1.0, 1.0, 1 + 2**-7, -(1 + 2**-7), -1.0, -1.0, 1 + 2**-6,
                                 0.0, 0.0, 2**-133, -0.0], dtype=torch.bfloat16)
        actual = _round_binary64_to_bf16(inputs)
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))

    def test_nearest_lowest_tie_matches_exhaustive_grid(self):
        stock = torch.zeros((1, 1), dtype=torch.bfloat16)
        delta = torch.ones((1, 1), dtype=torch.float64)
        target = 1.0 + 2**-8
        words, audit = _nearest(stock, delta, target)
        indices = torch.arange(MAX_NUMERATOR + 1, dtype=torch.float64) / DENOMINATOR
        all_rms = indices.to(torch.bfloat16).double()
        full = torch.argmin(torch.abs(all_rms - target)).item()
        self.assertEqual(audit["scale_numerator"], full)
        self.assertEqual(audit["achieved_rms"], 1.0)
        self.assertEqual(words.item(), 1.0)
        self.assertEqual(audit["bracket_rms"], (1.0, 1 + 2**-7))

    def test_fail_before_issuance_on_nominal_and_capped_exhaustion(self):
        base, writes = fixture(early=(0.0625, 0.0625), late=(0.125, 0.125))
        result = plan_age_transport(base, writes)
        self.assertEqual(result.reason_codes, ("nominal_high_below_floor",))
        self.assertFalse(result.issued)
        base, writes = fixture(late=(0.375, 1.0))
        self.assertIn("nominal_high_below_late_coverage", plan_age_transport(base, writes).reason_codes)
        base, writes = fixture(late=(0.41, 0.41))
        self.assertIn("insufficient_nominal_radius_separation", plan_age_transport(base, writes).reason_codes)
        base, writes = fixture()
        writes[ARMS[0]][64]["C"]["sham"] = repeated((0.0625, 0, 0), torch.float32)
        result = plan_age_transport(base, writes)
        self.assertIn("unattained_three_times_cap", result.reason_codes)
        self.assertFalse(result.issued)
        check = result.geometry["rays"][ARMS[0]][64]["low"]["C"]["removed"]
        self.assertAlmostEqual(check["max_achieved_rms"], 0.1875)

    def test_zero_and_false_finite_guards(self):
        base, writes = fixture()
        writes[ARMS[0]][64]["C"]["sham"].zero_()
        self.assertIn("zero_native_ray", plan_age_transport(base, writes).reason_codes)
        base, writes = fixture()
        writes[ARMS[0]][64]["C"]["sham"].fill_(torch.finfo(torch.float32).max)
        self.assertIn("nonfinite_three_times_cap", plan_age_transport(base, writes).reason_codes)
        base, writes = fixture()
        writes[ARMS[0]][64]["C"]["sham"][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid native CPU source bank"):
            plan_age_transport(base, writes)
        self.assertIsNone(_common_match([0, 1]))
        self.assertIsNone(_common_match([math.nan, 1]))
        self.assertAlmostEqual(_common_match([0.98, 1.02]), 0.04)

    def test_control_stop_keeps_valid_treatment_geometry(self):
        base, writes = fixture()
        base["C"]["sham"] = base["C"]["removed"].clone()
        result = plan_age_transport(base, writes)
        self.assertTrue(result.passed)
        self.assertFalse(result.base_high_passed)
        self.assertFalse(result.base_high)
        self.assertIn("zero_native_ray", result.geometry["base_high"]["C"]["sham"]["reason_codes"])

    def test_age_geometry_can_fail_despite_individually_good_rays(self):
        base, writes = fixture()
        base["C"] = {"removed": repeated((4, 8, 0)), "sham": repeated((4, 8, 1))}
        writes[ARMS[0]][64]["C"]["sham"] = repeated((0.5, 0.05, 0), torch.float32)
        writes[ARMS[0]][256]["C"]["sham"] = repeated((0.05, 0.5, 0), torch.float32)
        result = plan_age_transport(base, writes)
        self.assertEqual(result.reason_codes, ("early_late_angle_closure",))
        self.assertFalse(result.issued)
        check = result.geometry["early_late_angle"][ARMS[0]]["C"]["removed"]["high"]
        self.assertGreater(check["cosine_error"], 0.03)
        self.assertLess(result.geometry["symmetric_spread_by_dose"]["high"], 0.05)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
