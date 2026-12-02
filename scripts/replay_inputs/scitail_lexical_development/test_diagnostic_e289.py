"""Generated-only checks of role isolation, leakage features and metric accounting."""

import math
import unittest

import numpy as np

import diagnostic_e289 as d


def fixture_row(role, premise, hypothesis, label, group=0):
    row = d.source.Row(role, premise, hypothesis, label, frozenset(), frozenset())
    return d.Attached(row, group, "mixed_or_unresolved", False)


class GeneratedFixtureTests(unittest.TestCase):
    def test_frozen_lexical_features(self):
        value = d.overlap("not clear blue", "clear blue")
        self.assertEqual(value, (2 / 3, 1., 2 / 3, .5, 0., 1.5, 1.))
        self.assertAlmostEqual(d.surface("no ray 3.")[3], 1 / 3)
        self.assertAlmostEqual(d.surface("no ray 3.")[4], 1 / 3)

    def test_vocabulary_can_only_see_passed_texts(self):
        self.assertEqual(d.vocab(["seed seed token"] * 25 + ["rare"] * 24), {"seed": 0, "token": 1})
        matrix = d.indicators(["token held"], {"seed": 0, "token": 1})
        np.testing.assert_array_equal(matrix.toarray(), [[0, 1]])

    def test_scalar_metric_agreement(self):
        y = [0, 1, 1, 0]
        p = [.1, .8, .4, .7]
        actual = d.summarize_matrix(d.count_matrix(np.asarray(y), np.asarray(p), np.asarray(p) >= .5))
        nll = -sum(math.log(s if label else 1 - s) for label, s in zip(y, p)) / 4
        brier = sum((score - label) ** 2 for score, label in zip(p, y)) / 4
        self.assertEqual(actual["balanced_accuracy"], .5)
        self.assertAlmostEqual(actual["nll"], nll)
        self.assertAlmostEqual(actual["brier"], brier)
        self.assertAlmostEqual(actual["ece_5_equal_width"], .4)

    def test_paired_antisymmetry_known_signal_and_null(self):
        pairs = [
            d.Pair(fixture_row("train", "bright green grass", "green grass", "entails", j),
                   fixture_row("train", "dry black gravel", "green grass", "neutral", j))
            for j in range(12)
        ]
        original = d.pair_features(pairs)
        np.testing.assert_array_equal(d.pair_features(pairs, swap=True), -original)
        scale, model = d.fit_paired(pairs)
        self.assertTrue(np.all(model.decision_function(original / scale) > 0))
        null = d.summarize_matrix(d.paired_matrix(np.zeros(3)))
        self.assertEqual(null["balanced_accuracy"], .5)
        self.assertEqual(null["ece_5_equal_width"], 0.)
        self.assertAlmostEqual(null["nll"], math.log(2))

    def test_held_roles_rejected_before_feature_construction(self):
        rows = [fixture_row("test", "a rock", "a stone", "entails")]
        with self.assertRaisesRegex(d.DiagnosticError, "nontraining_ordinary_fit_input"):
            d.fit_ordinary(rows)
        with self.assertRaisesRegex(d.DiagnosticError, "nondevelopment_ordinary_score_input"):
            d.ordinary_predict(None, rows)

    def test_cluster_bootstrap_reuses_complete_groups(self):
        true = np.array([1, 1, 0, 0])
        prob = np.array([.8, .7, .2, .1])
        matrix = d.count_matrix(true, prob, prob >= .5)
        draws = d.grouped_replicates({"a": matrix}, [1, 1, 2, 2], 12)["a"]
        bad = d.confidence(draws[:, 0])["undefined_replicates"]
        self.assertTrue(1800 < bad < 2200)
        self.assertEqual(d.confidence(draws[:, 0])["percentile_95_interval"], [1., 1.])


if __name__ == "__main__":
    unittest.main()
