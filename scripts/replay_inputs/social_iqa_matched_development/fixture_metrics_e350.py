"""Independent generated Social IQa scorer checks, including the full-size roster."""

from copy import deepcopy
from fractions import Fraction
import itertools
import json
import math
from unittest import TestCase, main

import numpy as np

from metrics_e350 import DRAWS, ROWS, _aggregate, aggregate, cluster_intervals, letters, nll


ORDERS = ("012", "021", "102", "120", "201", "210")
CASES = ((-1., -1., -1.), (-4., -1., -2.), (-1., -1. - 2 ** -42, -1. - 2 ** -40),
         (-5., -10., -8.), (-5., -3., -4.), (-8., -2., -3.), (-8., -4., -1.))


def choose_naively(sequence, answer):
    high = max(sequence)
    ties = [i for i, value in enumerate(sequence) if value == high]
    return ties[0] == answer, ties == [answer], len(ties) > 1


def naive_nll(sequence, gold):
    gold_score = sequence[gold]
    return math.log(sum(math.exp(x - gold_score) for x in sequence))


def ordinary_fixture(n, *, steep=False):
    labels = [i % 3 for i in range(n)]
    groups = [f"ctx-{i // 5 if i % 5 < 4 else i + n}" for i in range(n)]
    chars = [[2 + i % 4, 7, 14] for i in range(n)]
    counts = {"full": [[4, 2, 1 + i % 3] for i in range(n)],
              "hide-context": [[2, 1 + i % 2, 8] for i in range(n)]}
    arms = []
    for ix in range(7):
        rows = []
        for i, y in enumerate(labels):
            full = list(CASES[(i + ix * 2) % len(CASES)])
            hide = list(CASES[(i * 2 + ix + 3) % len(CASES)])
            if steep:
                full = [-3., -3., -3.]
                full[y if ix % 2 else (y + 1) % 3] = -.5
            for m, sequence in (("full", full), ("hide-context", hide)):
                rows.extend({"ordinal": i, "mode": m, "solution": j,
                             "chars": chars[i][j], "target_tokens": counts[m][i][j],
                             "logprob_sum": sequence[j]} for j in range(3))
            base = [0., 0., 0.]
            if i % 3:
                base[(y + (i % 4 == 1)) % 3] = 1.25
            for o, order in enumerate(ORDERS):
                displayed = [base[int(j)] + [0.25, -0.5, 0.75][s] + o * 16 for s, j in enumerate(order)]
                rows.append({"ordinal": i, "mode": "letter-" + order, "solution": -1, "logits": displayed})
        arms.append(rows)
    return arms, labels, groups, chars, counts


def selected_sequence(wire, which, n, norm):
    start = 0 if which == "full" else 3
    field = {"raw": None, "character": "chars", "token": "target_tokens"}[norm]
    return [
        [row["logprob_sum"] / (row[field] if field else 1) for row in wire[12*i+start:12*i+start+3]]
        for i in range(n)
    ]


def percentile_independent(draws, q):
    draws = sorted(draws)
    index = (len(draws) - 1) * q
    lo = index.numerator // index.denominator
    return draws[lo] if index == lo else draws[lo] + (index - lo) * (draws[lo + 1] - draws[lo])


class ExactScoreAndCustody(TestCase):
    def test_explicit_alignment_exact_and_near_ties(self):
        labels = np.array([0, 1, 2, 2])
        canonical_rows = [(1., 1., 1.), (0., 4., 1.), (-2., -3., -2. + 2 ** -34), (1., 1., 1.)]
        raw = {}
        for view, order in enumerate(ORDERS):
            raw["letter-" + order] = np.array(
                [[base[int(o)] + [-.5, 0., 2.][j] + (view - 2) * 8. for j, o in enumerate(order)]
                 for base in canonical_rows])
        result = letters(raw, labels)
        pooled = result["pooled"]
        self.assertEqual(list(pooled["winner"]), [0, 1, 2, 0])
        self.assertEqual(pooled["ties"].tolist(), [True, False, False, True])
        self.assertEqual(pooled["strict"].tolist(), [False, True, True, False])
        self.assertEqual(result["all_six_strict"].tolist(), [False, True, False, False])
        aggregate_offsets = [2 ** 28, -2 ** 28, 2 ** 27, -2 ** 27, 2 ** 26, -2 ** 26]
        # Fixed large shifts with exactly representable input preserve all substantive margins.
        stable_first_three = {m: v[[0, 1, 3]] + delta for (m, v), delta in zip(raw.items(), aggregate_offsets)}
        moved = letters(stable_first_three, labels[[0, 1, 3]])["pooled"]
        self.assertEqual(moved["winner"].tolist(), [0, 1, 0])
        self.assertTrue(np.array_equal(moved["nll"], pooled["nll"][[0, 1, 3]]))
        np.testing.assert_allclose(pooled["nll"],
                                   [naive_nll(a, y) for a, y in zip(canonical_rows, labels)],
                                   rtol=0, atol=1e-15)
        self.assertEqual(nll(np.array([[0., -1e20, -1e20]]), np.array([2]))[0], 1e20)

    def test_independent_mixed_scores_and_context_effects(self):
        n = 11
        slots, labels, groups, chars, counts = ordinary_fixture(n)
        result = _aggregate(slots, labels, groups, chars, counts, n=n, draws=256)
        results = result["per_reader_in_slot_order"]
        direct_context = []
        for k, wire in enumerate(slots):
            for m in ("full", "hide-context"):
                group = results[k]["continuation"][m]
                for norm in ("raw", "character", "token"):
                    readout = [choose_naively(seq, label)
                               for seq, label in zip(selected_sequence(wire, m, n, norm), labels)]
                    canon, strict, ties = map(sum, zip(*readout))
                    self.assertEqual(group[norm]["correct"], canon)
                    self.assertEqual(group[norm]["strict_correct"], strict)
                    self.assertEqual(group[norm]["ties"], ties)
                expected_nll = [naive_nll(seq, y)
                                for seq, y in zip(selected_sequence(wire, m, n, "raw"), labels)]
                self.assertAlmostEqual(group["raw_option_nll"], sum(expected_nll) / n)
            independently_aligned = []
            strict_all = []
            for i, label in enumerate(labels):
                scores = [[0.] * 3 for _ in ORDERS]
                for view, order in enumerate(ORDERS):
                    for j, original_j in enumerate(order):
                        scores[view][int(original_j)] = wire[12*i+6+view]["logits"][j]
                independently_aligned.append([math.fsum(s) / 6 for s in zip(*scores)])
                strict_all.append(all(choose_naively(s, label)[1] for s in scores))
            letter = results[k]["alphabetic"]
            self.assertEqual(letter["pooled"]["correct"],
                             sum(choose_naively(s, y)[0] for s, y in zip(independently_aligned, labels)))
            self.assertEqual(letter["all_six_strict_correct"], sum(strict_all))
            self.assertEqual(len(letter["orders_display_to_original"]), 6)
            measured_ctx = results[k]["context_control"]["full_minus_hide_context_raw_accuracy"]
            expected_ctx = (results[k]["continuation"]["full"]["raw"]["correct"]
                            - results[k]["continuation"]["hide-context"]["raw"]["correct"]) / n
            self.assertAlmostEqual(measured_ctx, expected_ctx)
            direct_context.append(expected_ctx)
        average_direct_pair = sum(direct_context[k] - direct_context[d]
                                  for k, d in ((1, 2), (3, 4), (5, 6))) / 3
        name = "full_minus_hide_context_raw_accuracy"
        self.assertAlmostEqual(result["paired_KAM_minus_dot_by_metric"][name]["point_KAM_minus_dot"],
                               average_direct_pair)
        self.assertAlmostEqual(result["first_original_option_accuracy"], labels.count(0) / n)
        rendered = json.dumps(result, allow_nan=False)
        for forbidden in ('"winner"', '"logits"', '"logprob_sum"', 'ctx-0', '"expected_target_tokens"'):
            self.assertNotIn(forbidden, rendered)

    def test_exhaustive_unequal_clusters_primary_and_sensitivity(self):
        ids = np.asarray([0, 0, 0, 1, 2, 2], dtype=np.int64)
        matrix = np.asarray([[1., -1.], [1., -1.], [1., 0.], [1., 1.], [1., 0.], [1., 1.]])
        choices = np.asarray(list(itertools.product(range(3), repeat=3)), dtype=np.int64)
        d_m, d_f = cluster_intervals(matrix, ids, len(choices), selections=choices)
        explicit = ((0, 1, 2), (3,), (4, 5))
        low, high = Fraction(1, 40), Fraction(39, 40)
        for i in range(2):
            values_micro, values_fixed = [], []
            for order in choices:
                rows = [row for group in order for row in explicit[group]]
                sums = sum(int(matrix[row][i]) for row in rows)
                values_micro.append(Fraction(sums, len(rows)))
                values_fixed.append(Fraction(sums, len(ids)))
            expected_micro = [float(percentile_independent(values_micro, q)) for q in (low, high)]
            expected_fixed = [float(percentile_independent(values_fixed, q)) for q in (low, high)]
            np.testing.assert_allclose(d_m[i], expected_micro, rtol=0, atol=1e-15)
            np.testing.assert_allclose(d_f[i], expected_fixed, rtol=0, atol=1e-15)
        self.assertEqual(d_m[0].tolist(), [1., 1.])
        self.assertNotEqual(d_f[0].tolist(), [1., 1.])

    def test_score_order_and_sealed_geometries_fail_closed(self):
        values = ordinary_fixture(3)
        original_slots = values[0]
        for key, v in (("ordinal", False), ("solution", 2), ("mode", "hide-context"),
                       ("chars", 100), ("target_tokens", 100), ("logprob_sum", float("nan")),
                       ("logprob_sum", .000001)):
            perturbed = deepcopy(original_slots)
            perturbed[0][0][key] = v
            with self.subTest(key=key,value=v), self.assertRaises(ValueError):
                _aggregate(perturbed, *values[1:], n=3, draws=8)
        for v in ([0, 1], [0, 0, float("inf")]):
            perturbed = deepcopy(original_slots)
            perturbed[0][6]["logits"] = v
            with self.subTest(logits=v), self.assertRaises(ValueError):
                _aggregate(perturbed, *values[1:], n=3, draws=8)
        for labels, groups in (([0, True, 2], values[2]), (values[1], []), (values[1], [0, [], 1])):
            with self.assertRaises(ValueError):
                _aggregate(original_slots, labels, groups, *values[3:], n=3, draws=8)
        with self.assertRaises(ValueError):
            aggregate(*values)

    def test_exact_plus_two_point_boundary_and_seed_requirement(self):
        n = 50
        arms, labels, _, chars, counts = ordinary_fixture(n)
        groups = list(range(n))
        draws = np.broadcast_to(np.arange(n), (4, n))

        def contrast(wins):
            for slot, wire in enumerate(arms):
                for i, y in enumerate(labels):
                    won = i < wins.get(slot, 0)
                    target = y if won else (y + 1) % 3
                    for j in range(3):
                        wire[12*i+j]["logprob_sum"] = -.5 if j == target else -3.
            return _aggregate(arms, labels, groups, chars, counts, n=n, draws=len(draws),
                              selections=draws)["primary_raw_continuation_accuracy"]

        passed = contrast({1: 2, 3: 1})
        self.assertAlmostEqual(passed["paired_KAM_minus_dot"]["point_KAM_minus_dot"], .02)
        self.assertEqual(passed["positive_seed_pairs"], 2)
        self.assertIs(passed["practically_supported_KAM_gain"], True)
        single = contrast({1: 3})
        self.assertIs(single["point_gain_gate_pass"], True)
        self.assertEqual(single["positive_seed_pairs"], 1)
        self.assertIs(single["practically_supported_KAM_gain"], False)
        self.assertEqual(single["disposition"], "registered_useful_gain_unresolved")
        missed = contrast({})
        self.assertEqual(missed["disposition"], "registered_useful_gain_excluded_by_upper_interval")

    def test_complete_1954_rows_and_8192_paired_draws(self):
        result = aggregate(*ordinary_fixture(ROWS, steep=True))
        self.assertEqual(result["native_validation_rows"], 1954)
        self.assertEqual(result["scores_per_reader"], 23448)
        primary = result["primary_raw_continuation_accuracy"]
        self.assertEqual((primary["untouched"], primary["KAM_mean"], primary["dot_mean"]), (0., 1., 0.))
        self.assertEqual(primary["positive_seed_pairs"], 3)
        self.assertIs(primary["practically_supported_KAM_gain"], True)
        paired = primary["paired_KAM_minus_dot"]
        self.assertEqual(paired["fixed_seed_paired_context_interval_95"], [1., 1.])
        self.assertNotEqual(paired["fixed_observed_N_denominator_sensitivity_interval_95"], [1., 1.])
        self.assertEqual(result["context_cluster_uncertainty"]["draws"], DRAWS)
        par = primary["primary_untouched_comparisons"]
        self.assertEqual(par["KAM_minus_untouched"]["fixed_seed_paired_context_interval_95"], [1., 1.])
        self.assertEqual(par["dot_minus_untouched"]["fixed_seed_paired_context_interval_95"], [0., 0.])


if __name__ == "__main__":
    main(verbosity=2)
