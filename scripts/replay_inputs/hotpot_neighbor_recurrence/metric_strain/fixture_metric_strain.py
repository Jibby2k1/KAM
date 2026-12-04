"""Invented movement and auth fixtures. Optional closure check uses old code only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import grade_metric_strain as grade
import metric_strain as ms


ARCHIVED_STAGE = None


def panel_roles():
    return {"seeds": ms.SEEDS, "arms": ms.ARMS, "ages": ms.AGES}


def invented():
    rng = np.random.default_rng(76)
    strata = np.asarray([0] * 68 + [1] * 70, dtype=np.uint8)
    base = rng.integers(4, 12, size=(ms.FAMILIES, ms.DIMENSIONS)).astype(np.float64) / 16
    panel = np.broadcast_to(base, (3, 2, 4, *base.shape)).copy()
    panel[:, :, 3] += 1 / 16
    return panel, strata


def fake_recurrence(projection_sha256):
    return {"study": grade.RECURRENCE_STUDY, "scope": "archived_hotpotqa_development",
            "protocol_sha256": grade.RECURRENCE_PROTOCOL_SHA256, "projection_receipt_sha256": projection_sha256,
            "families": ms.FAMILIES, "cohort_families": dict(zip(ms.COHORTS, ms.COHORT_SIZES, strict=True)),
            "coordinates_per_family": ms.DIMENSIONS, "fit_seeds": list(ms.SEEDS), "arms": list(ms.ARMS), "ages": list(ms.AGES),
            "native_outcomes_opened": False, "individual_family_values_exported": False, "new_inference_run": False}


def write(path, value):
    data = json.dumps(value, sort_keys=True).encode() + b"\n"
    path.write_bytes(data)
    return sha256(data).hexdigest()


class MetricStrainFixture(unittest.TestCase):
    def test_registered_roles_split_disjoint_reproducible_and_balanced(self):
        data, strata = invented()
        first, second = ms.fixed_folds(strata)
        np.testing.assert_array_equal(np.sort(np.concatenate((first, second))), np.arange(ms.FAMILIES))
        self.assertFalse(np.intersect1d(first, second).size)
        for held, replay in zip((first, second), ms.fixed_folds(strata), strict=True):
            np.testing.assert_array_equal(held, replay)
            np.testing.assert_array_equal(np.bincount(strata[held]), [34, 35])
        with self.assertRaisesRegex(ValueError, "fixed axis labels"):
            ms.analyze(data, strata, seeds=ms.SEEDS, arms=ms.ARMS[::-1], ages=ms.AGES)
        with self.assertRaisesRegex(ValueError, "binary64"):
            ms.analyze(data.astype(np.float32), strata, **panel_roles())
        with self.assertRaisesRegex(ValueError, "counts changed"):
            ms.analyze(data, np.roll(np.r_[np.uint8(2), strata[1:]], 3), **panel_roles())

    def test_no_motion_and_common_translation(self):
        panel, strata = invented()
        x = panel[0, 0, 0]
        folds = ms.fixed_folds(strata)
        none = ms.transition(x, x.copy(), folds)
        self.assertEqual(none["classification"], ms.LOW_MOTION)
        self.assertIsNone(none["motion"]["fraction_squared_motion_in_mean_displacement"])
        moved = ms.transition(x, x + 1 / 16, folds)
        self.assertEqual(moved["classification"], ms.NEAR_SIMILARITY)
        self.assertEqual(moved["motion"]["rms"], 1 / 16)
        self.assertEqual(moved["motion"]["fraction_squared_motion_in_mean_displacement"], 1.0)
        self.assertEqual(moved["motion"]["centered_displacement_rms"], 0.)
        self.assertEqual(moved["pooled_held_strain"], 0.)
        for fold in moved["folds"]:
            self.assertEqual(fold["scale_fitted_on_opposite_fold"], 1.0)
            self.assertEqual(fold["held_pairs"], 2346)

    def test_common_reflection_and_contraction_recover_scale(self):
        panel, strata = invented()
        x = panel[0, 0, 0]
        for y in (0.75 - 0.5 * x, 0.25 + 0.5 * x):
            result = ms.transition(x, y, ms.fixed_folds(strata))
            self.assertEqual(result["classification"], ms.NEAR_SIMILARITY)
            self.assertEqual(result["pooled_held_strain"], 0.)
            self.assertGreater(result["motion"]["rms"], 0.005)
            for fold in result["folds"]:
                self.assertEqual(fold["scale_fitted_on_opposite_fold"], 0.5)
                self.assertEqual(fold["held_late_pair_rms"], 0.5 * fold["held_old_pair_rms"])

    def test_stable_neighbors_can_hide_substantial_nonuniform_change(self):
        rng = np.random.default_rng(85)
        _, strata = invented()
        points = np.concatenate([center + rng.uniform(-0.05, 0.05, size=46) for center in (0.16, 0.5, 0.84)])
        x = np.broadcast_to(points[:, None], (ms.FAMILIES, ms.DIMENSIONS)).copy()
        y = x.copy()
        y[46:92] += 0.125

        def neighbors(array):
            distances = np.abs(array[:, :1] - array[:, :1].T)
            np.fill_diagonal(distances, np.inf)
            return np.sort(np.argpartition(distances, 7, axis=-1)[:, :8], axis=-1)

        np.testing.assert_array_equal(neighbors(x), neighbors(y))
        result = ms.transition(x, y, ms.fixed_folds(strata))
        self.assertEqual(result["classification"], ms.DEFORMATION)
        self.assertTrue(all(fold["held_strain"] > ms.STRAIN_MAXIMUM for fold in result["folds"]))
        self.assertGreater(result["motion"]["centered_displacement_rms"], 0)

    def test_cross_fit_scale_uses_only_opposite_fold_and_degenerate_handling(self):
        panel, strata = invented()
        x = panel[0, 0, 0]
        a, b = ms.fixed_folds(strata)
        y = x.copy()
        y[a] = 0.25 + 0.5 * x[a]
        y[b] = x[b] + 1 / 16
        result = ms.transition(x, y, (a, b))
        self.assertEqual([fold["scale_fit_fold"] for fold in result["folds"]], [1, 0])
        self.assertEqual([fold["scale_fitted_on_opposite_fold"] for fold in result["folds"]], [1, 0.5])
        self.assertEqual([fold["held_strain"] for fold in result["folds"]], [1, 0.5])
        before, after = np.zeros_like(x), np.full_like(x, 0.3)
        result = ms.transition(before, after, (a, b))
        self.assertEqual(result["classification"], ms.DEGENERATE)
        self.assertIsNone(result["pooled_held_strain"])

    def test_authority_guard_and_aggregate_only_output(self):
        panel, strata = invented()
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            recurrence = root / "recurrence.safe.json"
            proto = root / "protocol.md"
            pin = write(recurrence, fake_recurrence(grade.PROJECTION_SHA256))
            proto_pin = write(proto, {"protocol": "generated only"})
            with patch.multiple(grade, RECURRENCE_SHA256=pin, PROTOCOL_SHA256=proto_pin):
                def load(owner, wanted_pin):
                    self.assertEqual(owner, root / "old" / "projection")
                    self.assertEqual(wanted_pin, grade.PROJECTION_SHA256)
                    return panel, strata

                loader = SimpleNamespace(load_projection=load, SEEDS=ms.SEEDS, ARMS=ms.ARMS, AGES=ms.AGES)
                args = (root / "old" / "projection", recurrence, proto)
                with patch.object(grade, "projector", return_value=loader) as admitted:
                    result = grade.reduce(*args)
                    admitted.assert_called_once_with(root / "old")
                self.assertEqual(result["primary_shared_classification"], ms.NEAR_SIMILARITY)
                self.assertEqual(result["by_fit"]["731201"]["matched_contrasts"]["192-256"]["held_strain_silu_minus_linear"], 0)
                self.assertFalse(result["family_profiles_exported"])
                self.assertFalse(result["family_identifiers_exported"])
                self.assertFalse(result["pairwise_distances_exported"])
                payload = json.dumps(result, allow_nan=False, sort_keys=True)
                self.assertNotIn("[[", payload)
                recurrence.write_text("{}\n")
                with patch.object(grade, "projector") as blocked:
                    with self.assertRaisesRegex(ValueError, "authority bytes differ"):
                        grade.reduce(*args)
                    blocked.assert_not_called()
                wrong = write(recurrence, fake_recurrence("b" * 64))
                with patch.object(grade, "RECURRENCE_SHA256", wrong):
                    with self.assertRaisesRegex(ValueError, "roster changed"):
                        grade.reduce(*args)

    def test_boundary_thresholds_and_positive_paired_meanings(self):
        fold = {"scale_fitted_on_opposite_fold": 1., "held_strain": ms.STRAIN_MAXIMUM,
                "scale_fit_old_pair_rms": ms.SPREAD_MINIMUM, "scale_fit_late_pair_rms": ms.SPREAD_MINIMUM,
                "held_old_pair_rms": ms.SPREAD_MINIMUM, "held_late_pair_rms": ms.SPREAD_MINIMUM}
        self.assertEqual(ms.classify(ms.MOTION_MINIMUM, [fold, fold]), (ms.NEAR_SIMILARITY, True))
        deformed = dict(fold, held_strain=np.nextafter(ms.STRAIN_MAXIMUM, 1.0))
        self.assertEqual(ms.classify(ms.MOTION_MINIMUM, [deformed, fold]), (ms.DEFORMATION, True))
        first = {"motion": {"rms": 0.1}, "pooled_held_strain": 0.05, "strains_interpretable_at_registered_spread": True}
        second = {"motion": {"rms": 0.2}, "pooled_held_strain": 0.1, "strains_interpretable_at_registered_spread": True}
        self.assertEqual(ms.contrast(first, second), {"motion_rms_silu_minus_linear": 0.1,
                                                      "held_strain_silu_minus_linear": 0.05})


class ArchiveLoaderFixture(unittest.TestCase):
    def test_exact_archived_source_can_grade_invented_projection(self):
        if ARCHIVED_STAGE is None:
            self.skipTest("optional archived source closure")
        panel, strata = invented()
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            stage = root / "stage"
            stage.mkdir(mode=0o700)
            for name in ("SOURCE.sha256", *(f"{module}.py" for module in grade.MODULES)):
                shutil.copyfile(ARCHIVED_STAGE / name, stage / name)
            projector = grade.projector(stage)
            fake_projection = stage / "projection"
            projection_pin = projector.save_projection(fake_projection, {}, panel, strata)
            protocol, recurrence = root / "prospect.md", root / "recurrence.safe.json"
            protocol_pin = write(protocol, {"protocol": "generated"})
            recurrence_pin = write(recurrence, fake_recurrence(projection_pin))
            with patch.multiple(grade, RECURRENCE_SHA256=recurrence_pin, PROTOCOL_SHA256=protocol_pin,
                                PROJECTION_SHA256=projection_pin):
                aggregate = grade.reduce(fake_projection, recurrence, protocol)
                self.assertEqual(aggregate["primary_shared_classification"], ms.NEAR_SIMILARITY)
                with (fake_projection / projector.PRIVATE).open("ab") as file:
                    file.write(b"tamper")
                with self.assertRaisesRegex(ValueError, "do not match the sealed manifest"):
                    grade.reduce(fake_projection, recurrence, protocol)
                with (stage / "roster_projection.py").open("ab") as file:
                    file.write(b"# changed helper\n")
                with self.assertRaisesRegex(ValueError, "independently pinned authority bytes differ"):
                    grade.reduce(fake_projection, recurrence, protocol)


if __name__ == "__main__":
    args = ArgumentParser()
    args.add_argument("--archived-stage", type=Path)
    ARCHIVED_STAGE = args.parse_args().archived_stage
    unittest.main(argv=[__file__])
