"""Invented-only tests for the pure graph recurrence layer."""

import json
import unittest

import numpy as np

import trajectory_recurrence as tr


def separated_grid():
    generator = np.random.default_rng(63439)
    return generator.uniform(0.15, 0.75, size=(24, tr.PROFILES))


def graph(profiles):
    return tr.neighbor_graph(tr.squared_distances(profiles))


class RecurrenceFixture(unittest.TestCase):
    def test_score_profile_preserves_site_roles_and_exact_ties(self):
        first = np.repeat(np.full((1, 4, 4), 1, dtype=np.float32), 2, axis=0)
        second = first.copy()
        reference = np.full((2, 4, 4), 2, dtype=np.float32)
        first[:, 0, 1] = 3
        second[:, 3, 3] = (1, 2)
        expected = np.zeros(tr.PROFILES, dtype=np.float64)
        expected[1] = 1
        expected[-1] = 0.25
        result = tr.score_profile((first, second), (reference, reference))
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(tr.score_profile((2 * first, 3 * second), (2 * reference, 3 * reference)), expected)
        with self.assertRaises(ValueError):
            tr.score_profile((first, second.astype(np.float64)), (reference, reference))
        with self.assertRaises(ValueError):
            tr.score_profile((first, second * np.float32(np.inf)), (reference, reference))

    def test_all_ties_keep_recurrence_one_but_no_alignment_excess(self):
        profiles = np.full((17, tr.PROFILES), 0.5)
        g = graph(profiles)
        indices = (np.arange(0, 7), np.arange(7, len(profiles)))
        maps = tr._reference_maps(indices, len(profiles), 5, np.random.default_rng(888))
        self.assertTrue(g.uniform)
        np.testing.assert_array_equal(g.weights.sum(axis=1), tr.NEIGHBORS)
        self.assertEqual(tr._compare(g, g, maps[0]), (1.0, 1.0))
        self.assertEqual(tr._graph_summary(g)["tied_across_cutoff"], len(profiles))

    def test_duplicate_profile_boundary_budget_is_permutation_equivariant(self):
        values = np.repeat(np.array([0.0, 1.0]), (7, 5))
        profiles = np.stack([values] * tr.PROFILES, axis=1)
        g = graph(profiles)
        self.assertEqual(g.weights[0, 0], 0)
        np.testing.assert_array_equal(g.weights[0, 1:7], 1)
        np.testing.assert_array_equal(g.weights[0, 7:], 0.4)
        perm = np.random.default_rng(6).permutation(len(g.weights))
        other = graph(profiles[perm])
        np.testing.assert_array_equal(other.weights, g.weights[np.ix_(perm, perm)])
        self.assertEqual(tr._graph_summary(g)["tied_across_cutoff"], len(values))

    def test_reference_mapping_and_sparse_mirror_match_dense_enumeration(self):
        profiles = separated_grid()
        # Exercise a switch to the sparse right operand without uniform shortcut.
        duplicates = profiles.copy()
        duplicates[:16] = profiles[0]
        left = graph(duplicates)
        right = graph(profiles)
        self.assertGreater(len(left.mass), len(right.mass))
        size = len(profiles)
        strata = (np.arange(0, size, 2), np.arange(1, size, 2))
        maps = tr._reference_maps(strata, size, 17, np.random.default_rng(19))
        for forward, inverse in maps:
            for p, q in zip(forward, inverse, strict=True):
                np.testing.assert_array_equal(p[q], np.arange(size))
                np.testing.assert_array_equal(p % 2, np.arange(size) % 2)
            expected = np.array([np.minimum(left.weights, right.weights[np.ix_(p, p)]).sum()
                                for p in forward]).mean() / (size * tr.NEIGHBORS)
            _, actual = tr._compare(left, right, (forward, inverse))
            self.assertAlmostEqual(actual, expected, places=14)

    def test_stable_translated_cloud_and_do_not_confuse_reindexing(self):
        profiles = separated_grid()
        stable = graph(profiles)
        translated = graph(profiles + 0.1)
        permutation = np.random.default_rng(123).permutation(len(profiles))
        relabeled = graph(profiles[permutation])
        inv = np.argsort(permutation)
        np.testing.assert_array_equal(stable.weights, translated.weights)
        self.assertEqual(tr._compare(stable, translated, (inv[None], permutation[None]))[0], 1)
        observed, reference = tr._compare(stable, relabeled, (inv[None], permutation[None]))
        self.assertLess(observed, 1)
        self.assertEqual(reference, 1)

    def test_rms_gap_certificate_and_exact_boundary(self):
        profiles = np.repeat((np.arange(15) / 16)[:, None], tr.PROFILES, axis=1)
        g = graph(profiles)
        self.assertEqual(g.kth_gap[0], 1 / 16)
        self.assertEqual(g.kth_gap[5], 1 / 16)
        self.assertEqual(g.kth_gap[4], 1 / 16)
        delta = g.kth_gap[0] / 4
        self.assertFalse(g.kth_gap[0] > 4 * delta)
        self.assertTrue(g.kth_gap[0] > 4 * np.nextafter(delta, 0))
        perturbed = profiles.copy()
        perturbed[0] += delta * 0.99
        perturbed[8] += delta * 0.99
        perturbed[9] -= delta * 0.99
        self.assertNotIn(9, np.flatnonzero(graph(perturbed).weights[0]))

    def test_full_matched_role_and_subsample_replay_with_invented_data(self):
        data = separated_grid()
        data = np.broadcast_to(data, (3, 2, 4, *data.shape)).copy()
        rng = np.random.default_rng(102)
        for fit in range(3):
            for age in range(1, 4):
                for group in (np.arange(0, 12), np.arange(12, 24)):
                    data[fit, 0, age, group] = data[fit, 0, age, rng.permutation(group)]
        strata = (np.arange(12), np.arange(12, 24))
        a = tr._run(data, strata, reference_draws=32, subsamples=10, subsample_draws=16)
        b = tr._run(data, strata, reference_draws=32, subsamples=10, subsample_draws=16)
        self.assertEqual(json.dumps(a, sort_keys=True, allow_nan=False), json.dumps(b, sort_keys=True, allow_nan=False))
        self.assertEqual(a["subsample_families_by_cohort"], {"linked": 9, "unlinked": 9})
        self.assertEqual(a["pooled_by_arm"]["top4-silu"]["observed_recurrence"], 1)
        self.assertEqual(a["decision"]["status"], "material-fixed-panel-recurrence-difference")
        self.assertGreater(a["silu_minus_linear_adjusted"], 0.05)
        self.assertEqual(set(a["by_fit"]), set(map(str, tr.SEEDS)))
        swapped = tr._run(data[:, ::-1], strata, reference_draws=32, subsamples=10, subsample_draws=16)
        self.assertAlmostEqual(swapped["silu_minus_linear_adjusted"], -a["silu_minus_linear_adjusted"], places=14)
        self.assertEqual(swapped["decision"]["silu_minus_linear_sign"], -1)

    def test_missed_decision_and_fixed_input_schema(self):
        self.assertEqual(tr._gate(0, np.zeros(3), np.zeros(256))["status"], "material-difference-gate-missed")
        gate = tr._gate(0.05, np.array([0.1, 0.01, 0.04]), np.r_[np.ones(230), np.zeros(26)])
        self.assertEqual(gate["status"], "material-difference-gate-missed")
        gate = tr._gate(0.05, np.array([0.1, 0.01, 0.04]), np.r_[np.ones(231), np.zeros(25)])
        self.assertEqual(gate["status"], "material-fixed-panel-recurrence-difference")
        panel = np.zeros((3, 2, 4, 138, tr.PROFILES), dtype=np.float64)
        cohorts = ["linked"] * 68 + ["unlinked"] * 70
        with self.assertRaisesRegex(ValueError, "fixed seed"):
            tr.analyze(panel, cohorts, seeds=tr.SEEDS[::-1], arms=tr.ARMS, ages=tr.AGES)
        with self.assertRaisesRegex(ValueError, "complete finite"):
            tr.analyze(panel.astype(np.float32), cohorts, seeds=tr.SEEDS, arms=tr.ARMS, ages=tr.AGES)
        with self.assertRaisesRegex(ValueError, "counts changed"):
            tr.analyze(panel, ["unknown", *cohorts[1:]], seeds=tr.SEEDS, arms=tr.ARMS, ages=tr.AGES)


if __name__ == "__main__":
    unittest.main()
