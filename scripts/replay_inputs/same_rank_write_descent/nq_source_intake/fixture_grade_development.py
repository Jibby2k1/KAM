"""Check decision signs and complete-pair uncertainty with invented score tensors."""

from unittest import TestCase, main

import numpy as np

from grade_development import AGES, BASES, BANDS, SHAPE, grade


class GradeDevelopment(TestCase):
    def setUp(self):
        self.bands = [BANDS[i // 8] for i in range(16)]
        self.nll = np.full(SHAPE, 2.5)
        self.nll[:, :, :, BASES.index("paired"), :, 0:2] -= np.array([0., .03, .04, .05, .06])[None, None, None, :, None]

    def test_matched_success_and_zero_variance(self):
        result = grade(self.nll, self.bands)
        decision = result["decision"]
        self.assertTrue(all(row["passes_development_gate"] for row in decision["routes"].values()))
        self.assertFalse(decision["positive_silu_interaction"])
        self.assertTrue(decision["silu_interaction_inside_equivalence_band"])
        self.assertFalse(decision["independent_confirmation_authorized"])
        point = result["paired_effects"]["top4-odd.marginal.early"]
        np.testing.assert_allclose(point["paired_simultaneous_ci95"], [.045, .045])

    def test_removed_degradation_fails_evidence_gate(self):
        self.nll[:, :, :, BASES.index("paired"), AGES.index(32), 2] += .25
        result = grade(self.nll, self.bands)
        checks = result["decision"]["routes"]["top4-odd"]["checks"]["marginal"]
        self.assertTrue(checks["removal_sensitivity_increases"])
        self.assertFalse(checks["removed_loss_preserved"])
        self.assertFalse(result["decision"]["routes"]["top4-odd"]["passes_development_gate"])

    def test_realized_interaction_and_distinct_stock_rejection(self):
        adjusted = self.nll.copy()
        adjusted[:, :, 1, BASES.index("paired"), 2:4, :2] -= .03
        self.assertTrue(grade(adjusted, self.bands)["decision"]["positive_silu_interaction"])
        adjusted[0, 0, 0, BASES.index("shuffled"), 0, 0] += .01
        with self.assertRaisesRegex(ValueError, "not identical"):
            grade(adjusted, self.bands)


if __name__ == "__main__":
    main()
