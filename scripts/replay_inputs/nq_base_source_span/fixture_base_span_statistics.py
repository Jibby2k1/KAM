"""Invented article score fixtures for all decisions in the pretrained span control."""
from copy import deepcopy
import json
from unittest import TestCase, main

import numpy as np

import base_span_statistics as score


BANDS = (score.BANDS[0],)*48 + (score.BANDS[1],)*48


def predecessor():
    decisions = {"focal_stock_gate_passed": True, "focal_witness_robust_positive": True,
                 "focal_specificity_robust_positive": True, "source_transport_replicated": True}
    decisions["architecture_contrasts"] = {
        score.PREDECESSOR_CONTRASTS[0]: {"gain_supported": False, "practically_equivalent": True,
                                       "positive_threshold_excluded": True, "classification": "practically_equivalent"},
        score.PREDECESSOR_CONTRASTS[1]: {"gain_supported": False, "practically_equivalent": False,
                                       "positive_threshold_excluded": False, "classification": "inconclusive"},
    }
    return decisions


def synthetic(w_delta=None, d_delta=None, *, bad_upper_band_stock=False):
    i = np.arange(score.N)
    fixed_w = .31 + .018 * np.sin(i/4.)
    fixed_d = .23 + .025 * np.cos(i/7.)
    fixed_stock = .24 + .03 * np.cos(i/6.)
    if bad_upper_band_stock:
        fixed_stock[:48] += .14
        fixed_stock[48:] = -.05
    delta_w = np.broadcast_to(np.array([[.020, .023], [.018, .025], [.019, .022]]), (score.N, 3, 2)) if w_delta is None else w_delta
    delta_d = np.broadcast_to(np.array([[-.007, .021], [-.006, .017], [-.009, .015]]), (score.N, 3, 2)) if d_delta is None else d_delta

    def arrays(w, specificity, stock_shift):
        removed = np.full_like(w, -2.5)
        sham = removed + stock_shift
        stock = np.stack((removed, sham), axis=-1)
        control = w - specificity
        joint = 1.2*w - .1*control
        bank = np.stack((w, control, joint), axis=-1)
        drift = np.array([.02, -.03, .01])
        patched = np.stack((removed[..., None] + bank + drift, sham[..., None] - bank + drift), axis=-2)
        embedding = patched.copy()
        embedding[..., 0, 2] = sham
        embedding[..., 1, 2] = removed
        edits = np.stack((embedding, patched), axis=-3)
        return stock, edits

    base = arrays(fixed_w, fixed_d, fixed_stock)
    fitted = arrays(fixed_w[:, None, None]+delta_w, fixed_d[:, None, None]+delta_d, fixed_stock[:, None, None]+np.zeros((3, 2)))
    return (*base, *fitted), (fixed_w, fixed_d, np.asarray(delta_w), np.asarray(delta_d))


def recomputed_radius(terms):
    w, d, delta_w, delta_d = terms
    articles = np.column_stack((w, d, delta_w[:, :, 0].mean(axis=1), delta_d[:, :, 0].mean(axis=1),
                               delta_w[:, :, 1].mean(axis=1), delta_d[:, :, 1].mean(axis=1)))
    random = np.random.Generator(np.random.PCG64(901303))
    low = random.integers(0, 48, (20_000, 48), dtype=np.int64)
    high = random.integers(48, 96, (20_000, 48), dtype=np.int64)
    boot = (articles[low].mean(axis=1) + articles[high].mean(axis=1)) / 2.
    return articles, float(np.quantile(np.max(np.abs(boot - articles.mean(axis=0)), axis=1), .95))


class NumericFixture(TestCase):
    def test_seedless_pairing_reproducibility_and_widths(self):
        arrays, terms = synthetic()
        first = score.analyze(*arrays, article_bands=BANDS, predecessor_decision=predecessor())
        second = score.analyze(*arrays, article_bands=BANDS, predecessor_decision=predecessor())
        self.assertEqual(json.dumps(first, sort_keys=True, allow_nan=False), json.dumps(second, sort_keys=True, allow_nan=False))
        independent, radius = recomputed_radius(terms)
        self.assertEqual(tuple(first["primary"]["family"]), score.PRIMARY)
        self.assertAlmostEqual(first["primary"]["common_radius"], radius, places=14)
        for index, name in enumerate(score.PRIMARY):
            estimate = first["primary"]["estimates"][name]
            self.assertAlmostEqual(estimate["mean"], independent[:, index].mean(), places=14)
            self.assertAlmostEqual(estimate["simultaneous_ci95"][1] - estimate["mean"], radius, places=14)
            for band, span in zip(score.BANDS, (slice(48), slice(48, None)), strict=True):
                self.assertAlmostEqual(estimate["by_width"][band], independent[span, index].mean(), places=14)
            if name.startswith("base:"):
                self.assertNotIn("by_fit", estimate)
        self.assertEqual(first["base_measurements_per_article"], 1)
        d = first["primary"]["estimates"]["top4-silu:D"]
        for i, seed in enumerate(score.SEEDS):
            self.assertAlmostEqual(d["by_fit"][str(seed)], terms[3][:, i, 1].mean(), places=14)
        bank = first["descriptive"]["base"]["cuts"]["post_block16"]["banks"]["W"]
        self.assertAlmostEqual(bank["host_neutral_drift"]["mean"], .02)
        self.assertAlmostEqual(bank["acquisition"]["mean"] - bank["loss"]["mean"], .04)
        self.assertTrue(first["decision"]["base"]["sufficiency_supported"])
        self.assertTrue(first["decision"]["architecture_advantage_lane_closed_by_equivalence"])
        self.assertFalse(first["scope"]["selective_coverage_after_trigger_asserted"])

    def test_mixed_fitted_increment_and_attenuation(self):
        delta_w = np.broadcast_to(np.array([[.092, -.090], [.094, -.090], [.091, -.087]]), (score.N, 3, 2))
        delta_d = np.broadcast_to(np.array([[.089, -.081], [.071, -.088], [.072, -.093]]), (score.N, 3, 2))
        arrays, _ = synthetic(delta_w, delta_d)
        result = score.analyze(*arrays, article_bands=BANDS, predecessor_decision=predecessor())
        decisions = result["decision"]
        self.assertTrue(decisions["base"]["sufficiency_supported"])
        self.assertTrue(decisions["fitted_arms"]["top4-linear"]["net_increment_supported"])
        self.assertTrue(decisions["fitted_arms"]["top4-silu"]["net_attenuation_supported"])
        self.assertFalse(decisions["base_sufficiency_and_both_arms_equivalent"])
        self.assertFalse(decisions["individual_arm_pass_establishes_silu_advantage"])
        self.assertTrue(decisions["fitted_contribution_claim_requires_reserved_replication"])

    def test_strict_gates_and_unresolved_targets(self):
        def item(value, interval, by_fit=(.1, .1, .1)):
            return {"mean": value, "simultaneous_ci95": interval, "by_fit": dict(zip(score.SEEDS, by_fit, strict=True))}
        inhibited = score.fitted_decision(item(.00, [-.04, .04], (-.02, .02, .01)), item(.065, [.04, .09]))
        self.assertFalse(inhibited["net_increment_supported"])
        self.assertTrue(inhibited["practical_gain_unresolved"])
        self.assertTrue(inhibited["specificity_interval_includes_positive_target"])
        exclusion = score.fitted_decision(item(.00, [-.11, .08]), item(.02, [.00, .04]))
        self.assertEqual(exclusion["classification"], "positive_specificity_target_excluded")
        self.assertEqual(exclusion["positive_target_excluded_by_contrast"], {"W": False, "D": True})
        self.assertFalse(exclusion["practically_equivalent"])
        touch = score.fitted_decision(item(.01, [-.03, .04]), item(.03, [.01, .05]))
        self.assertTrue(touch["specificity_interval_includes_positive_target"])
        self.assertFalse(touch["practically_equivalent"])
        self.assertTrue(touch["practical_gain_unresolved"])
        just_lower = score.fitted_decision(item(-.02, [-.05, .01]), item(-.04, [-.08, 0.], (-.01, -.1, -.2)))
        self.assertFalse(just_lower["practically_equivalent"])
        self.assertFalse(just_lower["net_attenuation_supported"])
        arrays, _ = synthetic(bad_upper_band_stock=True)
        result = score.analyze(*arrays, article_bands=BANDS, predecessor_decision=predecessor())
        stock = result["descriptive"]["base"]["stock_sham_minus_removed"]
        self.assertGreater(stock["mean"], .10)
        self.assertGreater(stock["pointwise_ci95"][0], 0.)
        self.assertFalse(result["decision"]["base"]["stock_gate_passed"])
        self.assertFalse(result["decision"]["architecture_advantage_lane_closed_by_equivalence"])

    def test_validation_and_predecessor_classification(self):
        arrays, _ = synthetic()
        gate = predecessor()
        old = score.admit_predecessor(gate)["original_architecture_contrasts"]
        self.assertTrue(old[score.PREDECESSOR_CONTRASTS[0]]["practically_equivalent"])
        self.assertTrue(old[score.PREDECESSOR_CONTRASTS[1]]["gain_unresolved"])
        excluded = deepcopy(gate)
        excluded["architecture_contrasts"][score.PREDECESSOR_CONTRASTS[1]].update(
            {"positive_threshold_excluded": True, "classification": "positive_threshold_excluded"})
        self.assertFalse(score.admit_predecessor(excluded)["original_architecture_contrasts"][score.PREDECESSOR_CONTRASTS[1]]["gain_unresolved"])
        changed = deepcopy(gate)
        changed["architecture_contrasts"][score.PREDECESSOR_CONTRASTS[0]]["gain_supported"] = True
        with self.assertRaisesRegex(ValueError, "both frozen"):
            score.analyze(*arrays, article_bands=BANDS, predecessor_decision=changed)
        changed = deepcopy(gate)
        changed["focal_specificity_robust_positive"] = False
        with self.assertRaisesRegex(ValueError, "original focal"):
            score.analyze(*arrays, article_bands=BANDS, predecessor_decision=changed)
        with self.assertRaisesRegex(ValueError, "original 48-then-48"):
            score.analyze(*arrays, article_bands=BANDS[::-1], predecessor_decision=gate)
        with self.assertRaisesRegex(ValueError, "seedless base"):
            score.analyze(np.repeat(arrays[0][:, None], 3, axis=1), *arrays[1:], article_bands=BANDS, predecessor_decision=gate)
        bad_edit = arrays[1].copy()
        bad_edit[0, 0, 0, 2] += .01
        with self.assertRaisesRegex(ValueError, "embedding-union"):
            score.analyze(arrays[0], bad_edit, *arrays[2:], article_bands=BANDS, predecessor_decision=gate)
        bad_edit[0, 1, 0, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "finite nonpositive float64"):
            score.analyze(arrays[0], bad_edit, *arrays[2:], article_bands=BANDS, predecessor_decision=gate)


if __name__ == "__main__":
    main()
