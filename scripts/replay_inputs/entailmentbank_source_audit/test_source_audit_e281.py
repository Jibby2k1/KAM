import unittest

from source_audit_e281 import SourceRecord, components, normalize, parse_proof


class SyntheticChecks(unittest.TestCase):
    def test_identity_normalization_retains_punctuation_and_digits(self):
        self.assertEqual(normalize("  Ｒａy\u00a0  ２.  "), "ray 2.")
        self.assertNotEqual(normalize("ray 2"), normalize("ray 2."))

    def test_distinct_two_leaf_single_step(self):
        graph = parse_proof("sent1 & sent2 -> hypothesis; ", {"sent1", "sent2"})
        self.assertEqual(
            (graph.issues, graph.leaves, graph.depth, graph.steps, graph.fanin, graph.reused),
            (set(), {"sent1", "sent2"}, 1, 1, (2,), 0),
        )

    def test_two_leaves_can_have_multistep_dag_and_reuse(self):
        graph = parse_proof(
            "sent1 & sent2 -> int1: generated text; "
            "int1 -> int2: generated continuation; int1 & int2 -> hypothesis;",
            {"sent1", "sent2"},
        )
        self.assertEqual(
            (graph.issues, graph.leaves, graph.depth, graph.steps, graph.fanin, graph.reused),
            (set(), {"sent1", "sent2"}, 3, 3, (2, 1, 2), 1),
        )

    def test_invalid_dags(self):
        facts = {"sent1", "sent2"}
        variants = {
            "duplicate_premise": "sent1 & sent1 -> hypothesis;",
            "duplicate_clause": "sent1 -> hypothesis; sent1 -> hypothesis;",
            "cycle": "int1 -> int2: generated; int2 -> int1: generated; int1 -> hypothesis;",
            "orphan_inference": "sent1 -> hypothesis; sent2 -> int1: generated;",
            "missing_leaf": "sent1 & sent3 -> hypothesis;",
            "missing_intermediate": "sent1 & int1 -> hypothesis;",
            "missing_hypothesis_root": "sent1 -> int1: generated;",
            "invalid_step_format": "sent1 -> int1; int1 -> hypothesis;",
            "proof_unavailable": "",
        }
        for expected, proof in variants.items():
            with self.subTest(expected=expected):
                self.assertIn(expected, parse_proof(proof, facts).issues)

    def test_publisher_distractor_bridges_exact_components(self):
        a = SourceRecord("train", "1", "qa", "ha", frozenset("a"), frozenset("ab"), False, False)
        b = SourceRecord("dev", "2", "qb", "hb", frozenset("b"), frozenset("bc"), False, False)
        c = SourceRecord("test", "3", "qc", "hc", frozenset("c"), frozenset("cd"), True, False)
        d = SourceRecord("test", "4", "qd", "hd", frozenset("d"), frozenset("de"), False, False)
        e = SourceRecord("train", "5", "qe", "he", frozenset("df"), frozenset("df"), False, False)
        self.assertEqual(sorted(map(len, components([a, b, c, d, e], 1))), [1, 1, 1, 1, 1])
        self.assertEqual(sorted(map(len, components([a, b, c, d, e], 2))), [1, 1, 1, 2])
        self.assertEqual(sorted(map(len, components([a, b, c, d, e], 3))), [5])


if __name__ == "__main__":
    unittest.main()
