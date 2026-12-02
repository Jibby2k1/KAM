from collections import Counter
import unittest

from source_audit_e283 import Row, lexical_bucket, memberships, normalize, row_bins, summarize_bins, words


def make(role, premise, hypothesis, label, question="sample question", source="Pub8Test"):
    return Row(role, premise, hypothesis, label, frozenset([(question, "answer")]), frozenset([source]))


class GeneratedFixtures(unittest.TestCase):
    def test_exact_text_and_word_normalization(self):
        self.assertEqual(normalize("  Ｒａｙ\u00a02. "), "ray 2.")
        self.assertNotEqual(normalize("ray 2"), normalize("ray 2."))
        self.assertEqual(words("it's object's it's a_b"), (5, {"it's", "object's", "a", "b"}))

    def test_frozen_rational_bucket_boundaries(self):
        fixed = frozenset("abcde")
        self.assertEqual([lexical_bucket(fixed, frozenset("abcde"[:x])) for x in range(6)],
                         [0, 1, 2, 3, 4, 4])

    def test_strict_pairs_and_duplicate_collapsing(self):
        base = make("test", "light blue", "light violet", "entails")
        neutral = make("test", "light green", "light violet", "neutral")
        extra = make("test", "light green orange", "light violet", "neutral")
        bins, diagnostics = row_bins([base, base, neutral, extra])
        totals = summarize_bins(bins)
        self.assertEqual(totals["strict"], Counter({"light violet": 1}))
        self.assertEqual(totals["strict_same_original_question_answer"], totals["strict"])
        self.assertEqual(diagnostics["same_label_repeat_occurrences"], 1)

    def test_conflicts_are_excluded_but_grouped(self):
        positive = make("test", "light blue", "light violet", "entails")
        conflict = make("test", "light blue", "light violet", "neutral")
        extra = make("test", "light green", "light violet", "neutral")
        bridge = make("train", "light blue", "violet sky", "neutral", "other question")
        bins, diagnostics = row_bins([positive, conflict, extra])
        self.assertEqual(summarize_bins(bins)["strict"], {})
        self.assertEqual(diagnostics["rows_in_conflicting_premise_hypothesis_keys"], 2)
        self.assertEqual([len(g) for g in memberships([positive, conflict, extra, bridge], True)], [4])

    def test_cross_column_text_edges_join_roles_only_in_primary_graph(self):
        train = make("train", "unique train premise", "bridge text", "entails", "train question")
        test = make("test", "bridge text", "unique hypothesis", "neutral", "test question")
        dev = make("dev", "unique hypothesis", "unique dev hypothesis", "neutral", "dev question")
        self.assertEqual([len(g) for g in memberships([train, test, dev], False)], [1, 1, 1])
        self.assertEqual([len(g) for g in memberships([train, test, dev], True)], [3])


if __name__ == "__main__":
    unittest.main()
