"""Generated cross-corpus shape, shared trajectories and gate checks."""
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

import replicate_recurrence as replica


class ReplicationFixture(TestCase):
    def test_joint_gate_requires_both_training_paths(self):
        yes = replica.decision(np.full((3, 2), .15), np.full((10, 2), .14))
        no = replica.decision(np.array([[.15, -.01], [.15, .25], [.15, .24]]), np.full((10, 2), .14))
        mixed = np.full((10, 2), -.15)
        mixed[:8] = .15
        self.assertEqual(yes["status"], "shared-stabilization-replicated")
        self.assertFalse(no["criteria"]["every_fit_positive_in_both_arms"])
        self.assertFalse(replica.decision(np.full((3, 2), .15), mixed)["criteria"]
                         ["at_least_ninety_percent_joint_positive_subsamples"])

    def test_profiles_recover_a_planted_shared_temporal_change(self):
        rng = np.random.default_rng(804)
        profiles = np.empty((3, 2, 4, sum(replica.SIZES), replica.base.PROFILES), dtype=np.float64)
        strata = np.repeat(replica.COHORTS, replica.SIZES)
        for s, a in np.ndindex(profiles.shape[:2]):
            frozen = rng.random(profiles.shape[-2:])
            rearranged = np.concatenate([rng.permutation(indices) for indices in
                                         (np.arange(148), np.arange(148, 167))])
            profiles[s, a, 0] = frozen[rearranged]
            profiles[s, a, 1:] = frozen
        with patch.multiple(replica, REFERENCE_DRAWS=24, SUBSAMPLE_DRAWS=12):
            result = replica.analyze(profiles, strata, seeds=replica.base.SEEDS, arms=replica.base.ARMS, ages=replica.base.AGES)
        unlinked = result["cohorts"]["unlinked"]
        self.assertEqual(unlinked["decision"]["status"], "shared-stabilization-replicated")
        self.assertEqual(unlinked["decision"]["joint_positive_subsamples"], 12)
        self.assertEqual(result["cohorts"]["linked"]["family_count"], 19)
        for arm in replica.base.ARMS:
            self.assertEqual(unlinked["arms"][arm]["by_transition"]["192-256"]["observed_recurrence"], 1.)

    def test_bad_state_map_closes_before_inference(self):
        bad = np.zeros((3, 2, 4, 167, 32))
        with self.assertRaisesRegex(ValueError, "state grid"):
            replica.analyze(bad, np.repeat(replica.COHORTS, replica.SIZES), seeds=replica.base.SEEDS,
                            arms=replica.base.ARMS[::-1], ages=replica.base.AGES)
        with self.assertRaisesRegex(ValueError, "family cohorts"):
            replica.analyze(bad, np.repeat("linked", 167), seeds=replica.base.SEEDS,
                            arms=replica.base.ARMS, ages=replica.base.AGES)


if __name__ == "__main__":
    main()
