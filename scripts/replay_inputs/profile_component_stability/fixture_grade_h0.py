"""Invented profile panels through the exact paired fold aggregation."""
import json
from types import SimpleNamespace
import unittest

import numpy as np

import grade_h0 as grade
import metric_strain as prior


def panel(count, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    old = rng.uniform(.2, .8, (3, 2, 1, count, 32))
    profiles = np.concatenate([old + rng.normal(0., .03 / (t + 1), old.shape) for t in range(4)], axis=2)
    folds = (np.arange(count // 2), np.arange(count // 2, count))
    scales = np.empty((3, 2, 3, 2))
    errors = np.empty_like(scales)
    per_fold = np.empty_like(scales)
    pooled = np.empty((3, 2, 3))
    motion = np.empty_like(pooled)
    for f in range(3):
        for a in range(2):
            for t in range(3):
                early, late = profiles[f, a, t:t + 2]
                aggregate = prior.transition(early, late, folds)
                motion[f, a, t] = prior.movement(early, late)["rms"]
                pooled[f, a, t] = aggregate["pooled_held_strain"]
                for h, held in enumerate(folds):
                    fit = folds[1-h]
                    record = prior.fit_fold(early[fit], late[fit], early[held], late[held])
                    scales[f, a, t, h] = record["scale_fitted_on_opposite_fold"]
                    errors[f, a, t, h] = record["held_max_pair_residual_absolute"]
                    per_fold[f, a, t, h] = record["held_strain"]
    return SimpleNamespace(profiles=profiles, folds=folds, scales=scales, held_max_pair_errors=errors,
                           whole_motion_rms=motion, pooled_held_strain=pooled, per_fold_held_strain=per_fold,
                           safe_scope=lambda: {"invented_shape": True})


class H0Grade(unittest.TestCase):
    def test_full_panel_and_matching_replayed_folds(self):
        first = panel(138, 1)
        second = panel(148, 2)
        result = grade.analyze_panels({"hotpot": first, "twowiki": second})
        self.assertEqual(result["comparisons_reported"], 72)
        self.assertFalse(result["profiles_or_unit_path_data_exported"])
        encoded = json.dumps(result, allow_nan=False)
        self.assertNotIn('"matrix"', encoded)
        cells = result["sources"]["hotpot"]["fit_transitions"]["731201"]["top4-linear"]["192-256"]["folds"]
        self.assertEqual([item["original_held_uniform_pair_error"] for item in cells], first.held_max_pair_errors[0,0,2].tolist())
        self.assertTrue(all(item["held_fold"] + item["fit_fold"] == 1 for item in cells))

    def test_reject_altered_prior_pair_error(self):
        source = panel(138, 3)
        source.held_max_pair_errors[0, 0, 0, 0] += .001
        with self.assertRaisesRegex(ValueError, "held pair error"):
            grade.analyze_panel(source, 138)


if __name__ == "__main__":
    unittest.main()
