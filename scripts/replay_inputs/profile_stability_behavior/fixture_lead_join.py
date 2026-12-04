"""Generated token-score and role checks, with no publisher or retained model data."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import archive_authority
import h0_geometry
import issue_lead_block as issuer
import lead_join as join


def source_fixture(root):
    rng = np.random.default_rng(94261)
    families, width = 8, 18
    widths = (width,) * (2 * families)
    pairs = np.arange(len(widths), dtype=np.int64).reshape(-1, 2)
    pairs[::2] = pairs[::2, ::-1]
    strata = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.uint8)
    masks = tuple((np.array([4, 5]), np.array([6, 7])) for _ in widths)
    offsets = np.arange(len(widths) + 1, dtype=np.int32) * width
    tapes, raw = {}, {}
    for s, seed in enumerate(join.SEEDS):
        for a, arm in enumerate(join.ARMS):
            for t, age in enumerate(join.AGES):
                scores = rng.normal(size=(len(widths), width, 4, 4)).astype(np.float32)
                indices = np.argsort(scores, axis=1)[:, -4:].transpose(0, 2, 3, 1).astype(np.int16)
                opts = np.zeros((len(widths), 2), dtype=np.float32)
                opts[pairs[:, 0], 1] = -np.arange(families) + a + 2 * t
                opts[pairs[:, 1], 1] = np.arange(families) + s + 3 * t
                arrays = dict(offsets=offsets, scores=scores.reshape(-1, 4, 4), top=indices, logits=opts)
                raw[seed, arm, age] = arrays
                tape = root / f"{seed}-{arm}-{age}.npz"
                stored = arrays if age != 64 else {**arrays, "top": np.array([{}], dtype=object),
                                                    "logits": np.array([{}], dtype=object)}
                with open(tape, "wb") as stream:
                    np.savez(stream, **stored)
                tape.chmod(0o600)
                tapes[seed, arm, age] = tape, sha256(tape.read_bytes()).hexdigest()
    source = join.SourceArchive("example", widths, pairs, strata, masks, tapes, "a" * 64, "b" * 64)
    profiles = np.empty((3, 2, 3, families, 32))
    scales = rng.uniform(.96, 1.04, size=(3, 2, 2, 2))
    errors = np.empty_like(scales)
    folds = (np.array([0, 2, 4, 6]), np.array([1, 3, 5, 7]))
    for s, seed in enumerate(join.SEEDS):
        for a, arm in enumerate(join.ARMS):
            for t, age in enumerate(join.AGES[:3]):
                p, _ = join.reduce_state({k: raw[seed, arm, age][k] for k in join.PROFILE_ONLY},
                                         source, geometry=True, outcomes=False)
                profiles[s, a, t] = p
            for t in range(2):
                for f, fold in enumerate(folds):
                    d0 = join._distance_matrix(profiles[s, a, t, fold])
                    d1 = join._distance_matrix(profiles[s, a, t + 1, fold])
                    errors[s, a, t, f] = np.abs(d1 - scales[s, a, t, f] * d0).max()
    geometry = join.EarlyGeometry(profiles, folds, scales, errors, source.projection_sha256)
    return source, geometry, raw


class JoinTest(unittest.TestCase):
    def test_roles_exact_rows_and_features(self):
        with TemporaryDirectory() as directory:
            source, geometry, original = source_fixture(Path(directory))
            withheld = []
            for key, (path, _) in source.tapes.items():
                if key[-1] == 256:
                    backup = path.with_suffix(".withheld")
                    path.rename(backup)
                    withheld.append((backup, path))
            features = join.build_features(source, geometry, h0_geometry.floyd_minimax)
            self.assertEqual(features.values.shape, (3, 2, 8, 13))
            self.assertFalse(features.values.flags.writeable)
            self.assertEqual(features.values[0, 0, 5, :5].tolist(), [18., 1., -2., 5., 2.5])
            self.assertEqual(features.values[0, 0, 5, -2:].shape, (2,))
            for backup, path in withheld:
                backup.rename(path)
            targets = join.build_targets(source)
            join.require_same_roster(features, targets)
            self.assertEqual(targets.values.shape, (3, 2, 8, 4))
            self.assertEqual(targets.values[0, 0, 5, [0, 2, 3]].tolist(), [-2., 2.5, 2.5])

            early = original[join.SEEDS[0], join.ARMS[0], 192]["top"][source.pairs[0]]
            late = original[join.SEEDS[0], join.ARMS[0], 256]["top"][source.pairs[0]]

            def specificity(top):
                return np.isin(top, [4, 5]).any(axis=-1).mean() - np.isin(top, [6, 7]).any(axis=-1).mean()

            self.assertEqual(targets.values[0, 0, 0, 1], specificity(late) - specificity(early))
            with self.assertRaisesRegex(ValueError, "commitments"):
                join.require_same_roster(features, join.JoinedBlock(targets.name, targets.columns, targets.values, "a" * 64))

    def test_stage_guard_and_native_score_semantics(self):
        with TemporaryDirectory() as directory:
            source, geometry, raw = source_fixture(Path(directory))
            with patch.object(join.os, "open", side_effect=AssertionError("no file should open")):
                with self.assertRaisesRegex(ValueError, "outside"):
                    join.read_state(source, join.SEEDS[0], join.ARMS[0], 256, "features")
                with self.assertRaisesRegex(ValueError, "outside"):
                    join.read_state(source, join.SEEDS[0], join.ARMS[0], 128, "targets")

            mistaken = geometry.profiles.copy()
            mistaken[0, 0, 0, 0, 0] = 1. - mistaken[0, 0, 0, 0, 0]
            bad = join.EarlyGeometry(mistaken, geometry.folds, geometry.scales, geometry.max_pair_errors, source.projection_sha256)
            with self.assertRaisesRegex(ValueError, "projected profiles differ"):
                join.build_features(source, bad, h0_geometry.floyd_minimax)

            arrays = dict(raw[join.SEEDS[0], join.ARMS[0], 128])
            arrays["top"] = arrays["top"].copy()
            first = int(source.pairs[0, 0])
            arrays["top"][first, 0, 0, 0] = arrays["top"][first, 0, 0, 1]
            with self.assertRaisesRegex(ValueError, "legal distinct"):
                join.reduce_state(arrays, source, geometry=False, outcomes=True)

    def test_exact_early_reader_skips_nonfinite_future(self):
        with TemporaryDirectory() as directory:
            work = Path(directory) / "only-generated.npz"
            profiles = np.arange(3 * 2 * 4 * 8 * 32, dtype=np.float64).reshape(3, 2, 4, 8, 32)
            profiles[:, :, 3] = np.nan
            strata = np.tile(np.array([0, 1], dtype=np.uint8), 4)
            with open(work, "wb") as stream:
                np.savez_compressed(stream, profiles=profiles, strata=strata)
            work.chmod(0o600)
            pin = sha256(work.read_bytes()).hexdigest()
            early, groups = archive_authority._read_early(work, pin, 8)
            self.assertEqual(early.shape, (3, 2, 3, 8, 32))
            self.assertTrue(np.array_equal(early, profiles[:, :, :3]))
            self.assertTrue(np.array_equal(groups, strata))
            with self.assertRaisesRegex(ValueError, "digest"):
                archive_authority._read_early(work, "f" * 64, 8)


    def test_prediction_lock_precedes_target_open(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, geometry, _ = source_fixture(root)
            features = join.build_features(source, geometry, h0_geometry.floyd_minimax)
            folds = np.tile(np.array([0, 1], dtype=np.uint8), 4)
            feature_path = root / "qualifications.private.npz"
            feature_pin = issuer.write_block(feature_path, features, folds)
            self.assertEqual(feature_path.stat().st_mode & 0o777, 0o600)
            issuer.admit_feature(feature_path, feature_pin, source, folds)
            prediction = root / "test-prediction.private.npz"
            with prediction.open("wb") as stream:
                shapes = (3, 2, len(source.pairs), 4)
                np.savez(stream, base=np.zeros(shapes), augmented=np.ones(shapes))
            prediction.chmod(0o600)
            predicted_pin = sha256(prediction.read_bytes()).hexdigest()
            model = root / "fitted-model.private.npz"
            model_words = dict(mean=np.zeros(13), scale=np.r_[0., np.ones(12)],
                               base_coefficients=np.zeros((18, 4)), augmented_coefficients=np.ones((19, 4)))

            def write_model(fields):
                with model.open("wb") as stream:
                    np.savez(stream, **fields)
                model.chmod(0o600)

            write_model(model_words)
            pristine_model = model.read_bytes()
            stage_pin = "0" * 64
            lock = dict(protocol_sha256=issuer.PROTOCOL, held_features_sha256=feature_pin,
                        held_alignment_sha256=source.alignment(), held_families_by_fold=[4, 4],
                        development_features_sha256="c" * 64, development_targets_sha256="d" * 64,
                        fitted_model_sha256=sha256(pristine_model).hexdigest(), held_prediction_sha256=predicted_pin,
                        stage_manifest_sha256=stage_pin, held_targets_opened=False)
            lock_path = root / "prediction-lock.private.json"
            lock_path.write_text(json.dumps(lock))
            lock_path.chmod(0o600)
            lock_pin = sha256(lock_path.read_bytes()).hexdigest()
            release = root / "out"
            release.mkdir(mode=0o700)
            args = SimpleNamespace(source="twowiki", phase="targets", protocol_sha256=issuer.PROTOCOL,
                                   protocol=root / "frozen.md", out=release / "future.private.npz",
                                   projection=root / "old-projection" / "exact",
                                   native_tapes=root / "old-native", authority=root / "authority",
                                   feature_block=(feature_path, feature_pin), prediction_lock=None,
                                   frozen_prediction=prediction, fitted_model=model, stage_manifest_sha256=stage_pin)
            with patch.object(issuer, "SIZES", {"twowiki": 8}), patch.object(issuer.prior, "signed"), \
                 patch.object(issuer, "_load", return_value=(source, None)), \
                 patch.object(issuer.auth, "fold_membership", return_value=folds):
                with patch.object(join, "build_targets", side_effect=AssertionError("future member opened before lock")):
                    with self.assertRaisesRegex(ValueError, "requires"):
                        issuer.issue(args)
                    args.prediction_lock = (lock_path, "f" * 64)
                    with self.assertRaisesRegex(ValueError, "sealed SHA"):
                        issuer.issue(args)
                    lock["held_targets_opened"] = True
                    lock_path.write_text(json.dumps(lock))
                    args.prediction_lock = (lock_path, sha256(lock_path.read_bytes()).hexdigest())
                    with self.assertRaisesRegex(ValueError, "outcome barrier"):
                        issuer.issue(args)
                    lock["held_targets_opened"] = False
                    lock_path.write_text(json.dumps(lock))
                    args.prediction_lock = (lock_path, lock_pin)
                    args.stage_manifest_sha256 = "1" * 64
                    with self.assertRaisesRegex(ValueError, "outcome barrier"):
                        issuer.issue(args)
                    args.stage_manifest_sha256 = stage_pin
                    model.write_bytes(pristine_model + b"changed")
                    with self.assertRaisesRegex(ValueError, "sealed SHA"):
                        issuer.issue(args)
                    failures = [
                        ({"scale": np.r_[-1., np.ones(12)]}, "nonnegative"),
                        ({"mean": np.r_[np.nan, np.zeros(12)]}, "non-finite"),
                        ({"base_coefficients": np.zeros((17, 4))}, "malformed"),
                        ({"extra": np.zeros(1)}, "unexpected"),
                    ]
                    for replacement, message in failures:
                        write_model({**model_words, **replacement})
                        wrong_lock = {**lock, "fitted_model_sha256": sha256(model.read_bytes()).hexdigest()}
                        lock_path.write_text(json.dumps(wrong_lock))
                        args.prediction_lock = (lock_path, sha256(lock_path.read_bytes()).hexdigest())
                        with self.assertRaisesRegex(ValueError, message):
                            issuer.issue(args)
                    model.write_bytes(pristine_model)
                    lock_path.write_text(json.dumps(lock))
                    args.prediction_lock = (lock_path, lock_pin)
                target_pin = issuer.issue(args)
            with np.load(args.out, allow_pickle=False) as members:
                self.assertEqual(set(members.files), {"values", "alignment_sha256", "folds"})
                self.assertEqual(members["values"].shape, (3, 2, 8, 4))
                self.assertEqual(members["alignment_sha256"].item(), source.alignment())
                self.assertTrue(np.array_equal(members["folds"], folds))
            self.assertEqual(sha256(args.out.read_bytes()).hexdigest(), target_pin)


if __name__ == "__main__":
    unittest.main()
