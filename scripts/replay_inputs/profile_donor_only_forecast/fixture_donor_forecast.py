"""Invented forecast and recipient custody tests, plus fixed bootstrap checks."""

import inspect
import json
import unittest

import numpy as np

import donor_forecast as df


def invented():
    rng = np.random.default_rng(4229)
    donors, recipient, outcomes = 32, 16, 4
    donor_strata = np.arange(donors, dtype=np.uint8) % 2
    folds = np.arange(recipient, dtype=np.uint8) % 2
    data = np.empty((3, 2, 2, donors, outcomes))
    early = rng.uniform(.35, .65, (3, 2, recipient, outcomes))
    centers = np.array([[.49, .47, .53, .51], [.54, .52, .47, .49]])
    transforms = np.stack([np.array([[0., -1., 0., 0.], [1., 0., 0., 0.],
                                     [0., 0., 0., -1.], [0., 0., 1., 0.]]),
                           np.diag([1., -1., 1., -1.])])
    for seed in range(3):
        for arm in range(2):
            data[seed, arm, 0] = .5 + rng.normal(0, .025, (donors, outcomes)) + .003 * seed
            data[seed, arm, 1] = centers[arm] + .94 * (data[seed, arm, 0] - .5) @ transforms[arm]
    return data, donor_strata, early, folds, centers, transforms


class DonorForecastFixture(unittest.TestCase):
    def test_out_of_fit_seal_and_analytic_forecast(self):
        data, strata, early, _, centers, transforms = invented()
        pred = df.forecast(data, strata, early)
        assert_close = np.testing.assert_allclose
        self.assertNotIn("recipient_late", inspect.signature(df.forecast).parameters)
        self.assertFalse(pred.values.flags.writeable)
        self.assertEqual(pred.values.shape, (3, 2, 5, 16, 4))
        for (f, arm), audit in zip(np.ndindex((3, 2)), pred.technical["cells"], strict=True):
            self.assertNotIn(df.SEEDS[f], audit["donor_seeds"])
            self.assertEqual(audit["method_status"], dict.fromkeys(df.METHODS, "issued"))
            self.assertAlmostEqual(audit["distance_scale"], .94, places=14)
            self.assertEqual(audit["shared_donor_rows_per_age"], 64)
            self.assertEqual(audit["within_fit_donor_distance_pairs"], 2 * 32 * 31 // 2)
            true_x, true_y = (data[[i for i in range(3) if i != f], arm, a].mean(axis=(0, 1))
                              for a in (0, 1))
            z = .94 * (early[f, arm] - true_x)
            self.assertTrue(np.all(true_y - centers[arm] < .03))
            identity, full, chord, polar, control = pred.values[f, arm]
            assert_close(identity, true_y + z, atol=2e-15, rtol=0)
            assert_close(full, true_y + z @ transforms[arm], atol=2e-15, rtol=0)
            assert_close(chord - identity, (full - identity) / 4, atol=2e-15, rtol=0)
            assert_close(np.linalg.norm(chord - identity, axis=-1),
                         np.linalg.norm(control - identity, axis=-1), atol=2e-15, rtol=0)
            assert_close(np.linalg.norm(polar - true_y, axis=-1),
                         np.linalg.norm(identity - true_y, axis=-1), atol=2e-15, rtol=0)
            self.assertGreaterEqual(audit["minimum_chord_singular_value"], .5 - 1e-14)
        changed = data.copy()
        changed[0, :, 1] += .05
        pred_change = df.forecast(changed, strata, early)
        np.testing.assert_array_equal(pred_change.values[0], pred.values[0])
        self.assertFalse(np.array_equal(pred_change.values[1:], pred.values[1:]))

    def test_frozen_shuffle_and_dose(self):
        _, strata, *_ = invented()
        actual = df._scrambled_indices(strata)
        rng = np.random.Generator(np.random.PCG64(903641))
        expected = np.stack([np.arange(len(strata)) for _ in range(3)])
        for fit in range(3):
            for group in (0, 1):
                indices = np.flatnonzero(strata == group)
                expected[fit, indices] = rng.permutation(indices)
        np.testing.assert_array_equal(actual, expected)
        identity = np.zeros((2, 4))
        shift = identity.copy()
        shift[0, 0] = .5
        self.assertEqual(df._matched_control(identity, shift, identity), (None, None, 1))
        observed, residual, unresolved = df._matched_control(identity, identity, identity)
        self.assertEqual((residual, unresolved), (0, 0))
        np.testing.assert_array_equal(observed, identity)

    def test_held_score_and_validation(self):
        data, strata, early, folds, *_ = invented()
        result = df.forecast(data, strata, early)
        original = result.values.copy()
        late = (result.values[:, :, 2] + result.values[:, :, 3]) / 2
        kw = {"recipient_folds": folds, "technical": result.technical, "draws": 853}
        safe = df.score_forecasts(result.values, late, **kw)
        self.assertTrue(safe["joint_decision_passed"])
        self.assertEqual(safe["forecast_complete_fit_arm_cells"], dict.fromkeys(df.METHODS, 6))
        self.assertEqual(safe["recipient_bootstrap_fold_sizes"], [8, 8])
        self.assertEqual(safe["paired_whole_family_pcg64_seed"], 903627)
        self.assertGreater(safe["simultaneous_primary_and_pointwise_secondary_intervals"]["chord_quarter"][0], .5)
        self.assertEqual(safe, df.score_forecasts(result.values, late, **kw))
        np.testing.assert_array_equal(original, result.values)
        alternate = df.score_forecasts(result.values, result.values[:, :, 0], **kw)
        self.assertFalse(alternate["joint_decision_passed"])
        self.assertEqual(alternate["bootstrap_status"], "undefined_zero_identity_error")
        self.assertIn('"forecast_complete_fit_arm_cells"', json.dumps(safe, allow_nan=False))
        with self.assertRaises(ValueError):
            df.score_forecasts(result.values, late, **{**kw, "recipient_folds": np.zeros_like(folds)})
        with self.assertRaises(ValueError):
            df.forecast(data, strata, np.copy(early).astype(np.float32))
        with self.assertRaises(ValueError):
            df.forecast(data, strata, early, seeds=df.SEEDS[::-1])

    def test_unresolved_keeps_registered_cells(self):
        data, strata, early, folds, *_ = invented()
        # No donor spread in one complete arm; the other arm remains scoreable.
        data[:, 0] = .50
        issued = df.forecast(data, strata, early)
        self.assertTrue(np.isnan(issued.values[:, 0]).all())
        self.assertTrue(np.isfinite(issued.values[:, 1]).all())
        safe = df.score_forecasts(issued.values, early, technical=issued.technical, recipient_folds=folds, draws=19)
        self.assertEqual(safe["forecast_complete_fit_arm_cells"], dict.fromkeys(df.METHODS, 3))
        self.assertEqual(safe["pooled_held_rms_auc"], dict.fromkeys(df.METHODS))
        self.assertFalse(safe["joint_decision_passed"])
        self.assertEqual(safe["held_fit_arms"][0]["held_rms_auc"], dict.fromkeys(df.METHODS))
        invalid = issued.values.copy()
        invalid[0, 0, 0, 0, 0] = 0.
        with self.assertRaisesRegex(ValueError, "complete or explicitly unresolved"):
            df.score_forecasts(invalid, early, technical=issued.technical, recipient_folds=folds, draws=19)


if __name__ == "__main__":
    unittest.main()
