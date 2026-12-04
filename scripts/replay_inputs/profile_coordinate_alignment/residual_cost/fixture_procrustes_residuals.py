"""Invented checks of signed move geometry and the archived nominal/rank-transfer ABI."""

from copy import deepcopy
from fractions import Fraction
from types import SimpleNamespace
import unittest

import numpy as np

import coordinate_procrustes as original
import procrustes_residuals as trial


def box(values):
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


def dq(y, p, x=(0.0,)):
    y, p, x = map(box, (y, p, x))
    return trial.report(x, y, p, identity_mse=original._mse(x, y), mapped_mse=original._mse(p, y))


def q(numerator, denominator=1):
    return trial.rational(Fraction(numerator, denominator))


class GeneratedResidualReplay(unittest.TestCase):
    def test_known_cases(self):
        wrong = dq((-1.0,), (1.0,))
        self.assertEqual(wrong["classification"], trial.NONPOSITIVE)
        self.assertEqual(wrong["residual_move_inner_product"], q(-1))
        self.assertEqual(wrong["move_energy"], q(1))
        self.assertEqual(wrong["sse_gain"], q(-3))
        self.assertEqual(dq((0.,), (1.,))["classification"], trial.NONPOSITIVE)
        over = dq((.25,), (1.,))
        self.assertEqual(over["classification"], trial.OVERSHOOT)
        self.assertEqual(over["sse_gain"], q(-1, 2))
        self.assertEqual(over["two_alignment_over_move"], q(1, 2))
        self.assertEqual(over["represented_prediction_energy_change"], q(1))
        tie = dq((.5,), (1.,))
        self.assertEqual(tie["classification"], trial.OTHER)
        self.assertTrue(tie["other_is_exact_break_even"])
        self.assertIsNone(tie["cancellation_condition"])
        good = dq((.75,), (1.,))
        self.assertEqual(good["classification"], trial.OTHER)
        self.assertTrue(good["other_is_strictly_helpful"])
        self.assertEqual(good["sse_gain"], q(1, 2))
        self.assertEqual(dq((1.,), (.5,), (.5,))["classification"], trial.NO_MOVE)
        pooled = dq((-.25, .25, .75, 0., .5), (1., 1., 1., 0., 1.), (0.,) * 5)
        self.assertEqual(pooled["family_direction_counts"], {**dict.fromkeys(trial.CATEGORIES, 1), trial.OTHER: 2})

    def test_cancellation_and_native_enclosure(self):
        just_below = dq((np.nextafter(.5, 0.),), (1.,))
        just_above = dq((np.nextafter(.5, 1.),), (1.,))
        self.assertEqual(just_below["classification"], trial.OVERSHOOT)
        self.assertEqual(just_above["classification"], trial.OTHER)
        self.assertEqual(just_below["sse_gain"], q(-1, 2**53))
        self.assertEqual(just_above["sse_gain"], q(1, 2**52))
        self.assertFalse(just_below["rounded_gain_sign_certified"])
        self.assertFalse(just_above["rounded_gain_sign_certified"])
        tiny = np.nextafter(0., 1.)
        with np.errstate(under="ignore"):
            subnormal = dq((tiny,), (tiny * 4,))
        self.assertEqual(subnormal["classification"], trial.OVERSHOOT)
        self.assertEqual(subnormal["sse_gain"], q(-1, 2**2145))
        for dtype in (np.float32, np.int64):
            x = box([1.]).astype(dtype)
            with self.assertRaisesRegex(ValueError, "binary64"):
                trial.inventory(x, x, x)
        with self.assertRaisesRegex(ValueError, "finite binary64"):
            trial.inventory(box([1.]), box([2.]), box([float("inf")]))
        with self.assertRaisesRegex(ValueError, "rounding envelope"):
            trial.report(box([.2]), box([.3]), box([.4]), identity_mse=.04, mapped_mse=.01)

    def test_registered_cut_and_transfer_replay(self):
        rng = np.random.default_rng(21)
        x = rng.uniform(.25, .75, (12, 4))
        left_reflect = np.diag([-1., -1., 1., 1.])
        right_reflect = np.diag([1., 1., -1., -1.])
        profiles = np.empty((1, 2, 4, 12, 4))
        for arm, matrix in enumerate((left_reflect, right_reflect)):
            profiles[0, arm, :3] = x
            profiles[0, arm, 3] = (x - .5) @ matrix + .5
        panel = SimpleNamespace(profiles=profiles, scales=np.ones((1, 2, 3, 2)),
                                strata=np.zeros(12, dtype=np.uint8), folds=(np.arange(6), np.arange(6, 12)),
                                seeds=(731201,), arms=original.GEOMETRY_ARMS, ages=(64, 128, 192, 256))
        ancestor = original.analyze_panel(panel.profiles, panel.strata, panel.folds, panel.scales,
                                          seeds=panel.seeds, arms=panel.arms, ages=panel.ages, draws=8)
        result = trial.decompose_panel(panel, ancestor, original)
        self.assertEqual(len(result["cells"]), 4)
        for cell in result["cells"]:
            self.assertEqual([row["relative_rank_cut"] for row in cell["own_map"]], list(original.RANK_CUTS))
            self.assertTrue(all(row["other_is_strictly_helpful"] for row in cell["own_map"]))
            self.assertFalse(any(row["other_is_strictly_helpful"] for row in cell["opposite_arm_map"]))
            self.assertTrue(all(Fraction(**row["own_minus_opposite_relative_gain"]) > 0
                                for row in cell["paired_by_relative_rank_cut"]))
        bad = deepcopy(ancestor)
        later = next(row for row in bad["cells"] if row["transition"] == trial.LATE)
        later["opposite_arm_map"][1]["rank"] += 1
        with self.assertRaisesRegex(ValueError, "cutoff audit or transfer"):
            trial.decompose_panel(panel, bad, original)


if __name__ == "__main__":
    unittest.main()
