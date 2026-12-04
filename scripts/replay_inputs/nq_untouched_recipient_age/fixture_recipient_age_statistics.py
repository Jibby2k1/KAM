"""Invented roles exercise the paired untouched-recipient estimator and gates."""

from copy import deepcopy
import json
import math
import unittest

import numpy as np

import recipient_age_statistics as lane


def banks(specificity, editorial=.0625, stock=None):
    stock = {"removed": -4., "sham": -3.} if stock is None else stock

    def cell(signal):
        return {"removed": stock["removed"] + signal, "sham": stock["sham"] - signal}

    return {"W": cell(specificity + editorial), "C": cell(editorial)}


def invented(*, cancel=False, base_high=.015625, mixed_signs=False):
    roster = [{"id": format(i + 453, "064x"), "width": 6400 if i % 2 else 2750} for i in range(13)]
    records = {}
    for fit_no, seed in enumerate(lane.SEEDS):
        output = []
        for i, row in enumerate(roster):
            donor_table = {}
            for donor_index, donor in enumerate(lane.MAPS):
                by_age = {}
                for age in lane.AGES:
                    by_dose = {}
                    for dose in lane.DOSES:
                        age_gain = .125 if i % 2 == 0 else .0625
                        if mixed_signs:
                            age_gain = .1875 if donor_index == 0 else -.0625
                            age_gain += fit_no * .015625
                        main = .125 + (age_gain if age == "256" else 0.) + (.015625 if dose == "high" else 0.)
                        interaction = .03125 if age == "256" and dose == "high" else 0.
                        by_dose[dose] = banks(0., editorial=main + interaction) if cancel else banks(main + interaction)
                    by_age[age] = by_dose
                donor_table[donor] = by_age
            output.append({"id": row["id"], "stock": {"removed": -4., "sham": -3.},
                           "arms": donor_table, "base": {"full": banks(.125), "high": banks(base_high)}})
        records[seed] = output
    return records, roster


class Tests(unittest.TestCase):
    def test_exact_factorial_and_equal_band_weights_with_uneven_interleaving(self):
        rows, roster = invented()
        result = lane.summarize(rows, roster)
        self.assertEqual(result["articles_by_width"], {"2k-4k": 7, "4k-8k": 6})
        expected = {"angle": .109375, "norm": .03125, "angle_minus_norm": .078125, "late_high": .265625}
        for key, value in expected.items():
            observed = result["primary"][key]
            self.assertEqual(observed["mean"], value)
            self.assertEqual(observed["paired_simultaneous_ci95"], [value, value])
            self.assertEqual(observed["by_fit"], dict.fromkeys(map(str, lane.SEEDS), value))
            self.assertEqual(observed["by_map"], dict.fromkeys(lane.MAPS, value))
        self.assertEqual(result["primary"]["angle"]["by_width"], {"2k-4k": .140625, "4k-8k": .078125})
        self.assertEqual(result["factorial_measures_pointwise"]["age_change_at_high"]["specificity"]["mean"], .125)
        self.assertEqual(result["factorial_measures_pointwise"]["interaction"]["specificity"]["mean"], .03125)
        self.assertEqual(result["bootstrap"]["simultaneous_radius"], 0.)
        self.assertTrue(result["decision"]["joint_residual_controls_passed"])
        self.assertEqual(result["decision"]["raw_u_positive_screen"],
                         {"angle": True, "norm": False, "angle_over_norm": True, "norm_over_angle": False})
        self.assertTrue(result["decision"]["practical_equivalence_within_plus_minus_0p05"]["norm"])
        self.assertEqual(result["residual_baselines_pointwise"]["full"]["witness_transport"]["mean"], .1875)
        self.assertEqual(result["residual_baselines_pointwise"]["full"]["editorial_transport"]["mean"], .0625)

        text = json.dumps(result, sort_keys=True, allow_nan=False)
        self.assertTrue(all(item["id"] not in text for item in roster))
        self.assertNotIn('"id"', text)
        self.assertNotIn('"stock"', text)
        self.assertTrue(all(len(pin) == 64 for pin in result["canonical_score_rows_sha256_by_fit"].values()))
        self.assertEqual(result["canonical_roster_sha256"], lane.commitment(roster))
        self.assertEqual(result, lane.summarize({str(k): v for k, v in rows.items()}, roster))

    def test_positive_without_matched_controls_and_exact_specificity_cancellation(self):
        rows, roster = invented(base_high=0.)
        result = lane.summarize(rows, roster)
        gate = result["decision"]
        self.assertEqual(gate["interpretation"], "positive_u_without_matched_x_calibration")
        self.assertTrue(gate["raw_u_positive_screen"]["angle"])
        self.assertFalse(gate["comparable_scale_positive_screen"]["angle"])
        self.assertFalse(gate["equivalence_eligible"])
        self.assertTrue(all(value is None for value in gate["practical_equivalence_within_plus_minus_0p05"].values()))
        canceled, _ = invented(cancel=True, base_high=0.)
        null = lane.summarize(canceled, roster)
        self.assertEqual(null["decision"]["interpretation"], "inconclusive_without_residual_controls")
        self.assertTrue(all(metric["mean"] == 0. for metric in null["primary"].values()))
        detail = null["factorial_measures_pointwise"]["angle"]
        self.assertEqual(detail["witness_transport"]["mean"], detail["editorial_transport"]["mean"])
        self.assertGreater(detail["witness_transport"]["mean"], 0.)
        null_calibrated, _ = invented(cancel=True)
        gate = lane.summarize(null_calibrated, roster)["decision"]
        self.assertTrue(all(gate["practical_equivalence_within_plus_minus_0p05"].values()))
        self.assertFalse(any(gate["raw_u_positive_screen"].values()))

    def test_signs_technical_invalid_and_bitwise_equivalence(self):
        rows, roster = invented(mixed_signs=True)
        result = lane.summarize(rows, roster)
        self.assertLess(result["primary"]["angle"]["by_map"]["top4-silu"], 0.)
        self.assertTrue(math.isfinite(result["primary"]["angle"]["mean"]))
        self.assertGreater(result["primary"]["angle"]["mean"], .05)
        self.assertFalse(result["decision"]["raw_u_positive_screen"]["angle"])
        self.assertFalse(lane.inside([-.05, .04]))
        self.assertFalse(lane.inside([-.04, .05]))
        inp = deepcopy(rows)
        inp[lane.SEEDS[0]].pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            lane.summarize(inp, roster)
        inp = deepcopy(rows)
        inp[lane.SEEDS[0]][0]["arms"]["top4-linear"]["64"]["high"]["W"]["removed"] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonpositive"):
            lane.summarize(inp, roster)
        inp = deepcopy(rows)
        inp[lane.SEEDS[1]][0]["base"]["full"]["C"]["sham"] -= .0625
        with self.assertRaisesRegex(ValueError, "exact across-fit replay"):
            lane.summarize(inp, roster)
        inp = deepcopy(rows)
        inp[lane.SEEDS[1]][0]["stock"]["removed"] -= .0625
        with self.assertRaisesRegex(ValueError, "exact across-fit replay"):
            lane.summarize(inp, roster)
        inp = deepcopy(rows)
        inp[lane.SEEDS[1]][0]["base"]["high"]["C"]["sham"] -= .0625
        lane.summarize(inp, roster)
        inp = deepcopy(rows)
        inp[lane.SEEDS[2]][0]["id"] = inp[lane.SEEDS[2]][1]["id"]
        with self.assertRaisesRegex(ValueError, "exact admitted article"):
            lane.summarize(inp, roster)
        with self.assertRaisesRegex(ValueError, "repeated article"):
            lane.summarize(rows, [roster[0], *roster[:-1]])
        with self.assertRaisesRegex(ValueError, "at least six"):
            lane.summarize(rows, [dict(row, width=2500 if i < 8 else 4097) for i, row in enumerate(roster)])
        self.assertFalse(lane.exact_fp64(np.array([-0.]), np.array([0.])))
        o = {"specificity": {"mean": .10, "paired_pointwise_ci95": [.001, .13]}}
        h = {"specificity": {"mean": .01, "paired_pointwise_ci95": [.001, .03]}}
        qualified_exact = lane.classify(result["primary"], {"full": o, "high": h})
        self.assertTrue(qualified_exact["joint_residual_controls_passed"])

    def test_same_paired_article_draws_cancel_common_nuisance(self):
        lengths = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0])
        indices = [np.flatnonzero(lengths == i) for i in (0, 1)]
        donor_agnostic = np.arange(13, dtype=float)[:, None, None] / 8
        final = np.broadcast_to(donor_agnostic, (13, 3, 2))
        variable = final + .5
        draws = lane.draws_by_width(indices, 2_000)
        np.testing.assert_allclose(lane.samples(variable, indices, draws) - lane.samples(final, indices, draws), .5)
        self.assertGreater(np.ptp(lane.samples(final, indices, draws)), 0.)


if __name__ == "__main__":
    unittest.main()
