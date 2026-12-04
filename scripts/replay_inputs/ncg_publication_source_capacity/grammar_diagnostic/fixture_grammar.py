"""Generated-only checks for the source structure diagnostic."""

import json
from pathlib import Path
import unittest

import acquire_ncg as acq
import audit_grammar as audit
from fixture_ncg import paper_fixture
import ncg_source_census as ncg


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
FLAT = b"(Secret subject||Secret predicate||Secret payload)\n"


class GrammarFixture(unittest.TestCase):
    def diagnose_graph(self, data):
        counts = audit.json_features(data)
        status = audit.strict_status(data, ncg.unit_edges, audit.GRAPH_STRICT_STOPS)
        audit.graph_failure_breakdown(counts, status)
        return counts, status

    def test_duplicate_keys_distinguished_from_invalid_json(self):
        duplicate = b'{"secret": {"only": {}, "only": {}}, "different": "known"}'
        shapes, status = self.diagnose_graph(duplicate)
        self.assertEqual(status, "invalid_json")
        self.assertEqual(shapes["duplicate_member_occurrences"], 1)
        self.assertEqual(shapes["objects_with_duplicate_members"], 1)
        self.assertEqual(shapes["strict_invalid_json_refined_duplicate_members"], 1)

        for broken, failure in (
            (b'{"secret":1,}', "trailing_comma_before_container_end"),
            (b'{"secret":{}} {"other": "secret"}', "extra_top_level_value"),
            (b'{"secret":{}} truncation', "extra_unparsed_tail"),
            (b'{"secret":"unterminated', "unterminated_string"),
            (b'{"secret":"\xff"}', "invalid_utf8"),
        ):
            with self.subTest(failure=failure):
                shapes, status = self.diagnose_graph(broken)
                self.assertEqual(status, "invalid_json")
                self.assertEqual(shapes["strict_invalid_json_refined_" + failure], 1)
                self.assertNotIn("secret", json.dumps(shapes))
                self.assertNotIn("duplicate_member_occurrences", shapes)

    def test_multi_entry_objects_are_not_automatically_invalid(self):
        packet = b'{"opaque": {"secret a": {}, "secret b": {}}}'
        shapes, status = self.diagnose_graph(packet)
        self.assertEqual(status, "pass")
        self.assertEqual(shapes["predicate_object_entry_count_two"], 1)
        self.assertNotIn("predicate_object_with_nonobject_members", shapes)

        shapes, status = self.diagnose_graph(b'{"opaque": {}}')
        self.assertEqual(status, "empty_information_unit")
        self.assertEqual(shapes["predicate_object_entry_count_empty"], 1)

    def test_named_evidence_in_map_vs_ordinary_scalar_member(self):
        mixed = b'{"opaque": {"secret": {}, "from sentence": "DO NOT EXPOSE"}}'
        shapes, status = self.diagnose_graph(mixed)
        self.assertEqual(status, "graph_object_dictionary_shape")
        self.assertEqual(shapes["predicate_object_nonobject_known_evidence_member_string"], 1)
        self.assertEqual(shapes["predicate_object_known_evidence_and_otherwise_object_members"], 1)
        self.assertEqual(shapes["strict_dictionary_stop_observed_known_evidence_positions_only"], 1)

        ordinary = b'{"opaque": {"raw private role": ["raw"], "raw value": 3}}'
        shapes, status = self.diagnose_graph(ordinary)
        self.assertEqual(status, "graph_object_dictionary_shape")
        self.assertEqual(shapes["predicate_object_nonobject_ordinary_member_array"], 1)
        self.assertEqual(shapes["predicate_object_nonobject_ordinary_member_number"], 1)
        self.assertEqual(shapes["strict_dictionary_stop_observed_ordinary_positions_only"], 1)
        self.assertNotIn("raw", json.dumps(shapes))

    def test_array_conventions_and_ordinary_known_field_types(self):
        graph = b'{"opaque": ["tail", {"from sentence": "private"}], "opaque2": ["tail2", "tail3"]}'
        shapes, status = self.diagnose_graph(graph)
        self.assertEqual(status, "pass")
        self.assertEqual(shapes["predicate_array_exact_string_object_pair"], 1)
        self.assertEqual(shapes["predicate_array_homogeneous_string"], 1)
        self.assertEqual(shapes["known_evidence_field_value_string"], 1)
        shapes, status = self.diagnose_graph(b'{"opaque": []}')
        self.assertEqual(status, "graph_object_list_shape")
        self.assertEqual(shapes["predicate_array_length_empty"], 1)

    def test_file_paper_counts_and_original_gate(self):
        passes = paper_fixture("private one", character=True)
        fails = paper_fixture("private two", character=True)
        fails["units"] = {
            "experimental-setup": (b'{"private": {"from sentence": "private", "other": {}}}', FLAT),
            "hyperparameters": (b'{"private": {"item": "private value"}}', b"(bad||arity)\n"),
        }
        coord = paper_fixture("private three", character=True)
        coord["entities"] = b"2\t0\t999\tprivate source\n"
        coord["units"] = {"experimental-setup": (b'{"PRIVATE":{},"PRIVATE":{}}', FLAT)}
        parts = {"SECRET-ID-A": passes, "SECRET-ID-B": fails, "SECRET-ID-C": coord}
        prior = ncg.census(parts, syntax_only=True)
        old = audit.replay_prior(parts, prior)
        self.assertEqual(old["syntax_pass_papers"], 1)
        self.assertEqual(old["syntax_stop_by_reason"], {"graph_object_dictionary_shape": 1})
        self.assertEqual(old["paper_coordinate_exclusions_by_reason"], {"phrase_convention_unresolved": 1})
        safe = audit.describe(parts)
        self.assertEqual(safe["all_papers"]["papers"], 3)
        self.assertEqual(safe["coordinate_valid_papers"]["papers"], 2)
        self.assertEqual(safe["coordinate_excluded_papers"]["papers"], 1)
        self.assertEqual(safe["coordinate_valid_papers"]["features"]["graph_strict_graph_object_dictionary_shape"],
                         {"occurrences": 2, "files": 2, "papers": 1})
        self.assertEqual(safe["coordinate_excluded_papers"]["features"]["graph_strict_invalid_json"],
                         {"occurrences": 1, "files": 1, "papers": 1})
        self.assertEqual(safe["paper_failure_partitions"], {
            "coordinate_excluded_graph": 1, "coordinate_valid_flat_graph": 1,
            "coordinate_valid_no_primary_file_failure": 1,
        })
        for marker in ("SECRET-ID", "Secret subject", "private source", "secret payload"):
            self.assertNotIn(marker, json.dumps(safe))
        with self.assertRaisesRegex(acq.SourceStop, "original_syntax_replay_mismatch"):
            audit.replay_prior(parts, {**prior, "syntax_pass_papers": 2})

    def test_actual_aggregate_authority_only(self):
        authority = acq.source_authority(BASE, BASE / "PROSPECT.md", acq.PROTOCOL_PIN, acq.LOCK_PIN)
        receipt = audit.admit_parent(BASE / "source-format-54241456.safe.json", audit.PARENT_PIN,
                                     authority, audit.RIGHTS_PIN, audit.SNAPSHOT_PIN)
        self.assertEqual(receipt["syntax_pass_papers"], 119)
        self.assertEqual(receipt["syntax_stop_by_reason"],
                         {"graph_object_dictionary_shape": 69, "invalid_json": 21})
        self.assertEqual(sum(receipt["paper_coordinate_exclusions_by_reason"].values()), 28)
        with self.assertRaisesRegex(acq.SourceStop, "unexpected_parent_authority_pin"):
            audit.admit_parent(BASE / "source-format-54241456.safe.json", "0" * 64,
                               authority, audit.RIGHTS_PIN, audit.SNAPSHOT_PIN)


if __name__ == "__main__":
    unittest.main(verbosity=2)
