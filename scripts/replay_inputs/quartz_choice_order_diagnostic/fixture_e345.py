"""Generated-only E345 exact tie, decomposition, class and resampling tests."""
from itertools import product
from math import isclose
import importlib.util
import unittest

import diagnostic_e345 as diag


def four_arms(rows):
    return [[[(a, 0.), (b, 0.)] for _ in range(4)] for a, b in rows]


def make_inputs():
    labels = [0, 0, 1, 0, 1, 1, 0, 1]
    groups = [0, 0, 0, 3, 4, 4, 6, 6]
    choices = [
        [(1., -1.), (0., 0.), (-1., 1.), (-1., -2.), (0., 2.), (1., 0.), (3., 2.), (-1., -1.)],
        [(1., -1.), (1., 0.), (-2., 1.), (0., -2.), (-1., 1.), (0., 2.), (3., -3.), (-.5, 1.)],
        [(4., 3.), (1., 2.), (-1., 1.), (-3., -1.), (-1., -2.), (2., 1.), (3., -2.), (-2., 5.)],
    ]
    return [four_arms(choices[slot % 3]) for slot in range(7)], labels, groups


class ExactIdentities(unittest.TestCase):
    def test_live_integer_width_keys_match_archived_string_keys_only_exactly(self):
        live = [{"model_key":"fixture","physical_batch_counts":{64:2,128:3,1024:5}}]
        saved = [{"model_key":"fixture","physical_batch_counts":{"64":2,"128":3,"1024":5}}]
        self.assertNotEqual(live, saved)
        self.assertTrue(diag.identical_json(live, saved))
        changed = [{"model_key":"fixture","physical_batch_counts":{"64":2,"128":4,"1024":5}}]
        self.assertFalse(diag.identical_json(live, changed))
        with self.assertRaisesRegex(ValueError, "duplicate_normalized_JSON_key"):
            diag.identical_json({64:2,"64":2}, {"64":2})

    def test_exhaustive_exact_displayed_ties_and_paired_identities(self):
        any_case = []
        # Independent expected identity is from literal printed winners, undoing
        # a mirror with a local option-ID map. It does not use c or h.
        for a, b, gold in product(range(-4, 5), range(-4, 5), range(2)):
            with self.subTest(native=a, mirror=b, gold=gold):
                report = diag.classify(a, b, gold)
                expected = {
                    "native": ((0, 1)[a < 0] == gold),
                    "mirror": ((1, 0)[b < 0] == gold),
                    "pooled": ((0, 1)[a < b] == gold),
                }
                flags = report.flags
                self.assertTrue(all(flags[k] == v for k, v in expected.items()))
                both = expected["native"] and expected["mirror"]
                self.assertEqual(flags["both"], both)
                self.assertLessEqual(flags["both"], flags["pooled"])
                self.assertEqual(int(flags["both"]) + int(flags["center_loss"]), int(flags["pooled"]))
                self.assertEqual(int(flags["native"]) + int(flags["native_spoil"]),
                                 int(flags["pooled"]) + int(flags["native_rescue"]))
                any_case.append(flags)
        self.assertEqual(len(any_case), 162)

    def test_exact_tie_boundary_all_four_orientations_and_zero(self):
        # For a negative displayed center the weak zero gap favors gold under
        # displayed-A ties. For a positive center the same weak gap is wrong.
        for a, b, gold in ((0, -2, 0), (-2, 0, 1)):
            r = diag.classify(a, b, gold)
            self.assertEqual((r.halfgap, r.center), (1., -1.))
            self.assertTrue(r.flags["both"])
        for a, b, gold in ((2, 0, 0), (0, 2, 1)):
            r = diag.classify(a, b, gold)
            self.assertEqual((r.halfgap, r.center), (1., 1.))
            self.assertFalse(r.flags["both"])
            self.assertTrue(r.flags["pooled"])
            self.assertTrue(r.flags["boundary_center_loss"])
        zero_A, zero_B = (diag.classify(0, 0, gold).flags for gold in (0, 1))
        self.assertTrue(zero_A["pooled"] and zero_A["boundary_center_loss"])
        self.assertFalse(zero_B["pooled"] or zero_B["center_loss"])
        self.assertFalse(zero_A["both"] or zero_B["both"])
        self.assertTrue(zero_A["native"] and zero_B["mirror"])

    def test_widened_dyadic_presentation_can_round_the_boundary(self):
        # Printed floating summaries are not used to classify algebraic ties.
        r = diag.classify(2.0**80, -(2.0**-30), 0)
        self.assertEqual(r.halfgap, abs(r.center))
        self.assertTrue(r.flags["both"] and not r.flags["boundary_center_loss"])
        for invalid in (float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                diag.classify(invalid, 0, 0)

    def test_native_class_counts_and_model_pair_flip_arithmetic(self):
        arrays, labels, _ = make_inputs()
        fits = diag.rows_from_logits(arrays, labels)
        for label, keep in diag.class_subsets(labels).items():
            summaries = [diag.summarize([model[i] for i in keep]) for model in fits]
            transitions = diag.paired_transitions(fits, keep)
            for seed, (k, d) in zip(diag.SEEDS, diag.PAIRS):
                s1, s2 = summaries[k]["counts"], summaries[d]["counts"]
                for tag in ("pooled", "native", "mirror", "both"):
                    t = transitions[str(seed)][tag]
                    self.assertEqual(sum(t.values()), len(keep))
                    self.assertEqual(s1[tag] - s2[tag], t["KAM_only_correct"]-t["dot_only_correct"])
                self.assertEqual(s1["both"]-s2["both"], s1["pooled"]-s2["pooled"]-
                                 (s1["center_loss"]-s2["center_loss"]))
        melted = [[row for row in model] for model in arrays]
        melted[3] = melted[3][:-1]
        with self.assertRaises(ValueError):
            diag.rows_from_logits(melted, labels)


@unittest.skipUnless(importlib.util.find_spec("numpy") is not None, "NumPy unavailable on local stdlib interpreter")
class GroupedFixture(unittest.TestCase):
    def test_fixed_multiplicity_and_class_dispersion_match_expanded_samples(self):
        import numpy as np

        arrays, labels, groups = make_inputs()
        latent = diag.rows_from_logits(arrays, labels)
        summaries = [{key: diag.summarize([row[ordinal] for ordinal in kept])
                      for key, kept in diag.class_subsets(labels).items()} for row in latent]
        fixed = [[0, 0, 3, 3], [1, 1, 1, 1], [0, 1, 2, 3], [2, 2, 0, 2]]
        paired = [[0, 0, 1], [0, 1, 2], [2, 0, 2], [1, 1, 2]]
        out = diag.grouped_report(latent, labels, groups, summaries, draws=4, selections=(fixed, paired))
        slots = diag.grouped_slots(groups)
        for key in ("all", "A", "B"):
            result = out["by_official_class"][key]
            fixed_seed_samples, crossed_seed_samples, moving_sd = [], [], []
            for draw, seed_sample in zip(fixed, paired):
                indices = [row for block in draw for row in slots[block]
                           if key == "all" or labels[row] == (key == "B")]
                if not indices:
                    continue
                fitted = [diag.summarize([model[row] for row in indices]) for model in latent]
                delta = [(fitted[k]["counts"]["both"]-fitted[d]["counts"]["both"])*100/len(indices)
                         for k, d in diag.PAIRS]
                fixed_seed_samples.append(sum(delta)/3)
                crossed_seed_samples.append(sum(delta[i] for i in seed_sample)/3)
                moving_sd.append(sum(fitted[k]["dispersion"]["center_sd"] -
                                     fitted[d]["dispersion"]["center_sd"] for k, d in diag.PAIRS)/3)
            def check(metric_name, field_name, distribution):
                expected = np.quantile(distribution, [.025, .975], method="linear")
                actual = result["contrasts"][metric_name][field_name]
                self.assertTrue(all(isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(actual, expected)))
            check("both", "fixed_seed_group_interval_95", fixed_seed_samples)
            check("both", "crossed_group_seed_interval_95_descriptive", crossed_seed_samples)
            check("center_sd", "fixed_seed_group_interval_95", moving_sd)
            self.assertEqual(result["omitted_empty_class_draws"], 4-len(fixed_seed_samples))


if __name__ == "__main__":
    unittest.main()
