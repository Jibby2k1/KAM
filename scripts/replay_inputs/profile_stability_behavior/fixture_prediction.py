"""Generated feature, null, and holdout-barrier checks for the registered grader."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from locked_prediction import digest, fit, grade, new_owner, npz_bytes
from temporal_model import FEATURES, TARGETS, fit_ridge, grade_frozen_predictions


def arrays():
    rng = np.random.default_rng(1)
    development = rng.normal(size=(3, 2, 138, len(FEATURES)))
    test = rng.normal(size=(3, 2, 148, len(FEATURES)))
    development[..., 0] = 2122.4

    def targets(features):
        output = rng.normal(scale=0.05, size=(*features.shape[:3], len(TARGETS)))
        output[..., 0] += 2 * features[..., -1]
        output[..., 1] += features[..., -1]
        return output

    return development, targets(development), test, targets(test)


def folds(array):
    return np.arange(array.shape[2], dtype=np.uint8) % 2


class GeneratedPrediction(unittest.TestCase):
    def test_positive_and_no_increment(self):
        development, dev_targets, test, test_targets = arrays()
        model = fit_ridge(development, dev_targets)
        self.assertEqual(model.scale[0], 0)
        base, augmented = model.predict(test)
        result = grade_frozen_predictions(base, augmented, test_targets, test, folds(test), draws=500, reference_draws=60)
        self.assertTrue(result["primary_margin_increment"])
        self.assertTrue(result["proximal_incidence_increment"])
        self.assertFalse(result["negative_control_letter_preference_increment"])
        self.assertLess(result["primary_correspondence_reference_quantiles"][-1], result["endpoints"][TARGETS[0]]["relative_improvement"])
        null = grade_frozen_predictions(base, base, test_targets, test, folds(test), draws=200, reference_draws=60)
        self.assertTrue(all(endpoint["relative_improvement"] == 0 for endpoint in null["endpoints"].values()))

    def test_zero_baseline_fails_only_its_own_comparison(self):
        dev, dev_targets, held, held_targets = arrays()
        base, augmented = fit_ridge(dev, dev_targets).predict(held)
        held_targets[..., 2] = base[..., 2]
        result = grade_frozen_predictions(base, augmented, held_targets, held, folds(held), draws=200, reference_draws=60)
        self.assertTrue(result["primary_margin_increment"])
        self.assertEqual(result["endpoints"][TARGETS[2]]["status"], "zero_baseline_error")
        self.assertIsNone(result["endpoints"][TARGETS[2]]["relative_improvement"])
        self.assertFalse(result["primary_and_proximal_pass_without_negative_control_pass"])

    def test_lock_before_target_and_reject_wrong_alignment(self):
        dev, dev_targets, held, held_targets = arrays()
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)

            def write(name, array, alignment):
                path = directory / name
                sha = new_owner(path, npz_bytes(values=array, folds=folds(array), alignment_sha256=alignment))
                return path, sha

            args = argparse.Namespace(
                stage_manifest_sha256="e" * 64,
                development_features=write("dev-features.npz", dev, "a" * 64),
                development_targets=write("dev-targets.npz", dev_targets, "a" * 64),
                held_features=write("held-features.npz", held, "b" * 64),
                prediction=directory / "prediction.npz", model=directory / "model.npz", receipt=directory / "lock.json",
            )
            fit(args)
            lock = digest(args.receipt.read_bytes())
            bad_args = argparse.Namespace(
                stage_manifest_sha256="e" * 64, model=args.model,
                lock=(args.receipt, lock), prediction=args.prediction, held_features=args.held_features,
                held_targets=write("wrong-order.npz", held_targets, "c" * 64), output=directory / "result.safe.json",
            )
            model_pin = args.model.read_bytes()
            args.model.write_bytes(b"bad-locked-model")
            with self.assertRaisesRegex(ValueError, "frozen SHA-256"):
                grade(bad_args)
            args.model.write_bytes(model_pin)
            with self.assertRaisesRegex(ValueError, "same authenticated family order"):
                grade(bad_args)
            self.assertFalse(bad_args.output.exists())
            bad_args.held_targets = write("held-targets.npz", held_targets, "b" * 64)
            grade(bad_args)
            result = json.loads(bad_args.output.read_bytes())
            self.assertEqual(result["prediction_lock_sha256"], lock)
            self.assertEqual(result["families"], 148)
            self.assertTrue(result["primary_margin_increment"])


if __name__ == "__main__":
    unittest.main()
