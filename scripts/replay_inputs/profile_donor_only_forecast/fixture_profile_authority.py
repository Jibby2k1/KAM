"""Generated projection, forecast-lock and Slurm-row custody tests."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import profile_authority as auth


def deposit(path, value):
    path.write_bytes(value)
    path.chmod(0o600)
    return sha256(value).hexdigest()


def projections(root, *, poisoned_future=False):
    root.mkdir(mode=0o700)
    strata = np.ones(167, dtype=np.uint8)
    strata[1:39:2] = 0
    profiles = np.full((3, 2, 4, 167, 32), np.nan, dtype=np.float64)
    profiles[:, :, 2] = np.linspace(.15, .35, 167)[None, None, :, None]
    if not poisoned_future:
        profiles[:, :, 3] = np.linspace(.45, .65, 167)[None, None, :, None]
    path = root / "profiles.private.npz"
    with path.open("wb") as stream:
        np.savez_compressed(stream, profiles=profiles, strata=strata)
    path.chmod(0o600)
    return profiles, strata, {"profiles_private_sha256": sha256(path.read_bytes()).hexdigest()}


def technical_fixture():
    return {"methods": list(auth.METHODS), "alpha": .25, "scramble_seed": 903641,
            "recipient_late_loaded_at_forecast_issue": False, "fitted_on": "HotpotQA donor fits only",
            "geometry_only": True,
            "cells": [{"recipient_seed": seed, "arm": arm, "method_status": dict.fromkeys(auth.METHODS, "issued"),
                       "donor_seeds": [other for other in auth.SEEDS if other != seed]}
                      for seed in auth.SEEDS for arm in auth.ARMS]}


class AuthorityTest(unittest.TestCase):
    def test_forecast_selects_only_192_and_original_unlinked(self):
        with TemporaryDirectory() as directory:
            original = Path(directory) / "generated-projection"
            profiles, strata, receipt = projections(original, poisoned_future=True)
            early, folds, alignment = auth._twowiki(original, receipt, "forecast")
            expected = np.take(profiles[:, :, 2], np.flatnonzero(strata), axis=2)
            self.assertTrue(np.array_equal(early, expected))
            self.assertEqual(early.shape, (3, 2, 148, 32))
            self.assertEqual(np.bincount(folds).tolist(), [74, 74])
            self.assertRegex(alignment, "^[a-f0-9]{64}$")
            with self.assertRaisesRegex(ValueError, "invalid native"):
                auth._twowiki(original, receipt, "grade", expected_alignment=alignment)
            with self.assertRaisesRegex(ValueError, "row and fold"):
                auth._twowiki(original, receipt, "grade", expected_alignment="f" * 64)

    def test_explicit_unresolved_method_requires_complete_nan_lane(self):
        data = np.zeros(auth.PREDICTIONS_SHAPE)
        tech = technical_fixture()
        tech["cells"][1]["method_status"]["scrambled_matched"] = "unresolved_scrambled_direction"
        with self.assertRaisesRegex(ValueError, "neither complete"):
            auth._prediction_words(data, tech)
        data[0, 1, 4] = np.nan
        auth._prediction_words(data, tech)
        data[0, 1, 4, 0, 0] = 0.
        with self.assertRaisesRegex(ValueError, "neither complete"):
            auth._prediction_words(data, tech)
        data[0, 1, 4] = np.nan
        tech["cells"][1]["donor_seeds"] = [auth.SEEDS[0], auth.SEEDS[1]]
        with self.assertRaisesRegex(ValueError, "omitted fit"):
            auth._prediction_words(data, tech)

    def test_grade_barrier_before_age256(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            authority = root / "hypothetical-stage"
            authority.mkdir(mode=0o700)
            stage = auth.Stage(authority, "a" * 64, "b" * 64)
            out = root / "forecast-output"
            out.mkdir(mode=0o700)
            original = root / "generated-projection"
            profiles, strata, receipt = projections(original)
            early, folds, alignment = auth._twowiki(original, receipt, "forecast")
            inputs = auth.ForecastInputs(np.zeros((3, 2, 2, 138, 32)), np.zeros(138, dtype=np.uint8),
                                         np.zeros(138, dtype=np.uint8), early, folds, alignment)
            expected = np.zeros(auth.PREDICTIONS_SHAPE)
            predict, lock = out / "predictions.private.npz", out / "prediction-lock.safe.json"
            pred_pin, lock_pin = auth.seal_predictions(stage, inputs, expected, technical_fixture(),
                                                        job_id="777", output=predict, lock_output=lock)
            accounting = out / "prediction-accounting.safe.txt"
            completion = b"777|COMPLETED|0:0|uf-dsi|hpg-default|billing=1,cpu=1,mem=2G,node=1|\n"
            job_pin = deposit(accounting, completion)
            args = dict(predictions=predict, predictions_sha256=pred_pin, forecast_lock=lock, forecast_lock_sha256=lock_pin,
                        prediction_job="777", grade_job="778", prediction_accounting=accounting,
                        prediction_accounting_sha256=job_pin)
            with patch.object(auth, "_selected_plane", side_effect=AssertionError("recipient numeric endpoint read too soon")), \
                 patch.object(auth, "_twowiki_manifest", return_value=receipt):
                for bad, reason in (
                    ({"prediction_job": "778"}, "distinct"), ({"prediction_accounting_sha256": "0" * 64}, "digest"),
                    ({"predictions_sha256": "0" * 64}, "provenance"), ({"forecast_lock_sha256": "0" * 64}, "digest"),
                ):
                    with self.assertRaisesRegex(ValueError, reason):
                        auth.prepare_grade_inputs(stage, original, **{**args, **bad})
                changed = completion.replace(b"COMPLETED", b"FAILED")
                failure_pin = deposit(accounting, changed)
                with self.assertRaisesRegex(ValueError, "CPU job failed"):
                    auth.prepare_grade_inputs(stage, original, **{**args, "prediction_accounting_sha256": failure_pin})
                opaque_bad_gpu = completion.replace(b"mem=2G", b"gres/gpu:rtx_pro_6000=1")
                bad_gpu_pin = deposit(accounting, opaque_bad_gpu)
                with self.assertRaisesRegex(ValueError, "CPU-only"):
                    auth.prepare_grade_inputs(stage, original, **{**args, "prediction_accounting_sha256": bad_gpu_pin})
                deposit(accounting, completion)
                good_lock = lock.read_bytes()
                bad_lock = json.loads(good_lock)
                bad_lock["recipient_alignment_sha256"] = "d" * 64
                other_pin = deposit(lock, json.dumps(bad_lock).encode("ascii"))
                with self.assertRaisesRegex(ValueError, "row and fold"):
                    auth.prepare_grade_inputs(stage, original, **{**args, "forecast_lock_sha256": other_pin})
                deposit(lock, good_lock)
            with patch.object(auth, "_twowiki_manifest", return_value=receipt):
                result = auth.prepare_grade_inputs(stage, original, **args)
            self.assertTrue(np.array_equal(result.recipient_256, np.take(profiles[:, :, 3], np.flatnonzero(strata), axis=2)))
            self.assertTrue(np.array_equal(result.predictions, expected))
            self.assertTrue(np.array_equal(result.recipient_folds, folds))
            self.assertEqual(result.recipient_alignment_sha256, alignment)
            self.assertFalse(result.recipient_256.flags.writeable)


if __name__ == "__main__":
    unittest.main()
