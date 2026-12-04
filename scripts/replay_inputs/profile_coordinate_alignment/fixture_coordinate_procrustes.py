import json
import unittest

import numpy as np

from coordinate_procrustes import (
    NOMINAL_CUT, RANK_CUTS, _projection_summary, _stratified_permutations,
    analyze_panel, identified_map,
)


class AlignmentFixture(unittest.TestCase):
    def test_exact_polar_and_rank_deficient_identity_completion(self):
        theta = .62
        q = np.array([[np.cos(theta), -np.sin(theta), 0, 0],
                      [np.sin(theta), np.cos(theta), 0, 0],
                      [0, 0, 1, 0], [0, 0, 0, 1]])
        close = np.testing.assert_allclose
        for values in ([4., 2., 1., .5], [4., 2., 0., 0.]):
            spectrum = np.diag(values)
            raw = spectrum @ q
            fit = identified_map(np.linalg.svd(raw))
            close(fit.matrix, q, rtol=0, atol=3e-15)
            self.assertEqual(fit.rank, sum(s > 0 for s in values))
            if fit.rank < 4:
                # Both fit Procrustes equally, but flipping unconstrained axes
                # increases Frobenius distance to the identity.
                competitor = q @ np.diag([1., 1., -1., -1.])
                close(np.trace(fit.matrix.T @ raw), np.trace(competitor.T @ raw), atol=3e-15)
                self.assertGreater(np.trace(fit.matrix), np.trace(competitor))
        # Rotating the arbitrary SVD null basis cannot change the selected map.
        u, s, vt = np.linalg.svd(np.diag([4., 2., 0., 0.]) @ q)
        rotation = q[:2, :2]
        u[:, 2:] = u[:, 2:] @ rotation
        vt[2:] = rotation @ vt[2:]
        close(identified_map((u, s, vt)).matrix, q, rtol=0, atol=3e-15)

    def test_unidentified_and_near_cutoff_cases(self):
        x = np.zeros((4, 4))
        x[0, 1] = 1
        fit = identified_map(np.linalg.svd(x))
        self.assertEqual(fit.status, "unresolved_identity_completion")
        self.assertIsNone(fit.matrix)
        self.assertLess(fit.null_overlap_minimum, 1e-8)
        near_null = np.diag([1., 1., -5e-9, 0.])
        maps = [identified_map(np.linalg.svd(near_null), cut) for cut in RANK_CUTS]
        self.assertEqual([fit.rank for fit in maps], [3, 2, 2])
        self.assertEqual(maps[0].matrix[2, 2], -1.)
        self.assertEqual(maps[1].matrix[2, 2], 1.)
        no_motion_information = identified_map(np.linalg.svd(np.zeros((4, 4))))
        self.assertEqual(no_motion_information.status, "no_identified_reorientation")
        np.testing.assert_array_equal(no_motion_information.matrix, np.eye(4))
        # Orthogonal reflections are included by design.
        full_mirror = identified_map(np.linalg.svd(np.diag([4., 3., -2., 1.])), NOMINAL_CUT)
        self.assertAlmostEqual(np.linalg.det(full_mirror.matrix), -1.)

    def test_source_cells_and_opposite_control(self):
        rng = np.random.default_rng(111)
        centered = rng.normal(size=(36, 4)) * .025
        q = np.array([[0., -1., 0., 0.], [1., 0., 0., 0.],
                      [0., 0., 0., -1.], [0., 0., 1., 0.]])
        profiles = np.empty((1, 2, 2, 36, 4))
        profiles[0, :, 0] = centered + .47
        profiles[0, 0, 1] = 1.1 * centered @ q + .53
        profiles[0, 1, 1] = .9 * centered @ q.T + .50
        scales = np.array([[[[1.1, 1.1]], [[.9, .9]]]])
        strata = np.tile([0, 1], 18)
        folds = (np.arange(18), np.arange(18, 36))
        kw = {"seeds": (101,), "arms": ("top4-linear", "top4-silu"), "ages": (192, 256), "draws": 29}
        report = analyze_panel(profiles, strata, folds, scales, **kw)
        self.assertEqual(report["late_screen"], {"transition": "192-256", "passed_cells": 4,
                                                  "total_cells": 4, "all_fixed_cells_pass": True})
        for cell in report["cells"]:
            self.assertLess(cell["own_map"][1]["held_rms_auc"], 4e-16)
            self.assertLess(cell["opposite_arm_map"][1]["identity_sse_reduction_fraction"], -.8)
            self.assertEqual(cell["correspondence_reference"]["valid_draws"], 29)
            self.assertTrue(0 < cell["projection"]["projection_motion_squared_fraction"] < 1)
        profile_out = json.dumps(report, allow_nan=False, sort_keys=True)
        self.assertNotIn('"matrix"', profile_out)
        self.assertEqual(profile_out, json.dumps(
            analyze_panel(profiles, strata, folds, scales, **kw), allow_nan=False, sort_keys=True))
        with self.assertRaises(ValueError):
            analyze_panel(profiles, strata, (folds[0], folds[0]), scales, **kw)
        with self.assertRaises(ValueError):
            analyze_panel(profiles.astype(np.float32), strata, folds, scales, **kw)
        with self.assertRaises(ValueError):
            analyze_panel(profiles, strata, folds, scales * 0., **kw)
        with self.assertRaises(ValueError):
            analyze_panel(profiles, strata, folds, scales, **{**kw, "arms": ("top4-silu", "top4-linear")})

    def test_controls_and_physical_projection(self):
        strata = np.array([2, 2, 4, 4, 4, 8])
        orders = _stratified_permutations(strata, np.random.default_rng(701), 17)
        np.testing.assert_array_equal(strata[orders], np.tile(strata, (17, 1)))
        with self.assertRaises(ValueError):
            _stratified_permutations(np.arange(6), np.random.default_rng(701), 17)
        x = np.ones((3, 4)) * .5
        in_plane = x + np.array([.15, .04, .15, .04])
        contrast = _projection_summary(x, in_plane)
        np.testing.assert_allclose(contrast["centroid_late_auc"], [.595, .055], atol=1e-15)
        self.assertAlmostEqual(contrast["projection_motion_squared_fraction"], 1.)
        omitted_motion = _projection_summary(x, x + np.array([.1, 0., -.1, 0.]))
        self.assertAlmostEqual(omitted_motion["projection_motion_squared_fraction"], 0.)
        self.assertIsNone(_projection_summary(x, x)["projection_motion_squared_fraction"])

    def test_zero_denominator(self):
        profiles = np.full((1, 2, 2, 8, 4), .5)
        result = analyze_panel(profiles, np.zeros(8, dtype=np.uint8), (np.arange(4), np.arange(4, 8)),
                               np.ones((1, 2, 1, 2)), seeds=(1,), arms=("top4-linear", "top4-silu"),
                               ages=(64, 128), draws=4)
        self.assertFalse(result["late_screen"]["all_fixed_cells_pass"])
        self.assertTrue(all(cell["own_map"][1]["identity_sse_reduction_fraction"] is None
                            and cell["correspondence_reference"]["valid_draws"] == 0
                            for cell in result["cells"]))


if __name__ == "__main__":
    unittest.main()
