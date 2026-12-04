"""Invented examples for the NCG evidence-placement reconciliation."""

from hashlib import sha256
import json
from pathlib import Path
import unittest

import acquire_ncg as acq
import audit_grammar as grammar
from fixture_ncg import paper_fixture
import ncg_source_census as ncg
import reconcile_placement as addon


BASE = Path(__file__).resolve().parent.parent
KNOWN = "from sentence"


def encode(tree):
    return json.dumps(tree, ensure_ascii=False).encode()


def flat_for(triples):
    return "".join("(" + "||".join(triple) + ")\n" for triple in triples).encode()


def assumed_geometry(parts):
    lines, marked, _, phrases, _ = ncg.paper_geometry(parts)
    return lines, marked, phrases


def source_setup():
    data = paper_fixture(1, prefix="é  ", character=True)
    geometry = assumed_geometry(data)
    source = geometry[0][1].text
    graph = encode({"collects": {"batch size": {"is": "16"}, "another fixture role": {"notes": "later"},
                                 KNOWN: source}})
    flat = flat_for([
        ("Contribution", "collects", "batch size"), ("batch size", "is", "16"),
        ("Contribution", "collects", "another fixture role"), ("another fixture role", "notes", "later"),
    ])
    return data, geometry, graph, flat


class PlacementFixture(unittest.TestCase):
    def test_exact_descendant_provenance_without_making_an_ancestor_witness(self):
        data, geometry, graph, flat = source_setup()
        self.assertEqual(grammar.strict_status(graph, ncg.unit_edges, grammar.GRAPH_STRICT_STOPS),
                         "graph_object_dictionary_shape")
        edges, anchors = addon.interpret(graph)
        self.assertEqual(len(edges), 4)
        self.assertEqual(len(anchors), 1)
        self.assertEqual(anchors[0].field_path, ("collects", KNOWN))
        self.assertEqual(anchors[0].scope_path, ("collects",))
        placed, counts = addon.reconcile(edges, anchors, addon.flat_occurrences(flat), geometry)
        self.assertEqual(len(placed), 1)
        witness = placed[0]
        self.assertEqual(witness.edge.object_path, ("collects", "batch size", "is"))
        self.assertEqual(witness.edge.subject_path, ("collects", "batch size"))
        self.assertEqual(witness.flat_statement_ordinal, 1)
        self.assertEqual(witness.sentence_ordinal, 2)
        self.assertEqual([data["native"][a:b].decode() for a, b in witness.byte_spans], ["batch size", "is", "16"])
        self.assertEqual(counts["exact_placement_edge_paths"], 1)
        counts = addon.one_unit(graph, flat, geometry)
        self.assertEqual(counts["addon_documented_structure_parsed"], 1)
        self.assertEqual(counts["new_structure_exact_flat_label_set"], 1)

    def test_competing_unannotated_path_blocks_even_before_flat_labels(self):
        _, geometry, _, _ = source_setup()
        extended = geometry[0][1].text[:-1] + "color tags yellow ."
        native = ncg.source_lines((extended + "\n").encode())
        phrases = {0: {(1, 3), (3, 4), (4, 5)}}  # Only the batch-size triple is annotated.
        graph = encode({"collects": {"batch size": {"is": "16"}, "color": {"tags": "yellow"}, KNOWN: extended}})
        flat = flat_for([
            ("Contribution", "collects", "batch size"), ("batch size", "is", "16"),
            ("Contribution", "collects", "color"),
        ])
        result = addon.one_unit(graph, flat, (native, {0}, phrases))
        self.assertEqual(result["new_structure_flat_label_set_disagrees"], 1)
        self.assertEqual(result["unavailable_competing_scope_edge_paths"], 1)
        self.assertFalse(result["exact_placement_fields"])

    def test_duplicate_paths_are_not_collapsed_into_one_lexical_label(self):
        _, geometry, _, _ = source_setup()
        source = geometry[0][1].text
        graph = encode({"collects": {"batch size": {"is": ["16", ["16", {"noted": "private suffix"}]]},
                                     KNOWN: source}})
        edges, anchors = addon.interpret(graph)
        same = [edge.object_path for edge in edges if edge.triple == ("batch size", "is", "16")]
        self.assertEqual(same, [("collects", "batch size", "is", 0), ("collects", "batch size", "is", 1, 0)])
        flat = flat_for(dict.fromkeys(edge.triple for edge in edges))
        placed, counts = addon.reconcile(edges, anchors, addon.flat_occurrences(flat), geometry)
        self.assertFalse(placed)
        self.assertEqual(counts["unavailable_competing_scope_edge_paths"], 1)

    def test_ambiguous_native_scope_and_multiline_evidence(self):
        _, geometry, graph, flat = source_setup()
        tree = json.loads(graph)
        source = tree["collects"][KNOWN]
        tree["collects"][KNOWN] = source + "\nsecond native fragment"
        stats = addon.one_unit(encode(tree), flat, geometry)
        self.assertEqual(stats["addon_documented_structure_parsed"], 1)
        self.assertEqual(stats["unavailable_multiline_field_unavailable"], 1)
        same_line = ncg.source_lines((source + "\n" + source + "\n").encode())
        stats = addon.one_unit(graph, flat, (same_line, {0, 1}, geometry[2]))
        self.assertEqual(stats["unavailable_evidence_line_not_unique"], 1)
        stats = addon.one_unit(graph, flat, (geometry[0], set(), geometry[2]))
        self.assertEqual(stats["unavailable_evidence_line_not_marked"], 1)
        stats = addon.one_unit(graph, flat, None)
        self.assertEqual(stats["unavailable_coordinate_exclusion"], 1)

    def test_existing_local_evidence_and_repeated_flat_labels_are_guarded(self):
        _, geometry, graph, flat = source_setup()
        tree = json.loads(graph)
        tree["collects"]["batch size"][KNOWN] = "other marked or unmarked sentence"
        stats = addon.one_unit(encode(tree), flat, geometry)
        self.assertEqual(stats["unavailable_conflicting_legacy_attachment"], 1)
        duplicate = flat + b"(batch size||is||16)\n"
        stats = addon.one_unit(graph, duplicate, geometry)
        self.assertEqual(stats["unavailable_flat_edge_occurrence_not_unique"], 1)

    def test_scoped_evidence_conflicts_across_branch_anchors(self):
        _, geometry, _, _ = source_setup()
        first = "Find batch size is 16 ."
        second = "Read batch size is 16 ."
        lines = ncg.source_lines((first + "\n" + second + "\n").encode())
        phrases = {0: {(1, 3), (3, 4), (4, 5)}, 1: {(1, 3), (3, 4), (4, 5)}}
        graph = encode({"collects": {"shell": {"joins": {"batch size": {"is": "16"}, KNOWN: second}},
                                     KNOWN: first}})
        edges, anchors = addon.interpret(graph)
        flat = flat_for(edge.triple for edge in edges)
        stats = addon.one_unit(graph, flat, (lines, {0, 1}, phrases))
        self.assertEqual(stats["unavailable_competing_evidence_locations_for_edge"], 2)
        self.assertEqual(len(anchors), 2)

    def test_original_graph_parity_ordinary_children_and_invalid_json(self):
        normal = encode({"routes": {KNOWN: {"uses": ["private tail", {"notes": "private detail"}]}}})
        unchanged = addon.one_unit(normal, flat_for([("A", "B", "C")]), None)
        self.assertEqual(unchanged["legacy_ordered_triples_exact"], 1)
        ordinary = encode({"collects": {"batch size": {"is": "16"}, "ordinary key": "opaque value",
                                        KNOWN: "batch size is 16 ."}})
        denied = addon.one_unit(ordinary, flat_for([("A", "B", "C")]), None)
        self.assertEqual(denied["addon_structure_unavailable_ordinary_object_map_value_not_object"], 1)
        observed = addon.one_unit(b'{"collects": {"from sentence": "private\nliteral"}}',
                                  flat_for([("A", "B", "C")]), None)
        self.assertEqual(observed["addon_closed_original_invalid_json"], 1)
        duplicate = addon.one_unit(b'{"private":{},"private":{}}', flat_for([("A", "B", "C")]), None)
        self.assertEqual(duplicate["addon_closed_original_invalid_json"], 1)

    def test_safe_aggregation_uses_no_private_values(self):
        data, _, graph, flat = source_setup()
        data["units"] = {"experimental-setup": (graph, flat)}
        counts = addon.measure({"PRIVATE-PAPER-ID": data})
        encoded = json.dumps(counts)
        for marker in ["PRIVATE-PAPER-ID", "batch size", "another fixture role", "is 16"]:
            self.assertNotIn(marker, encoded)
        self.assertEqual(counts["coordinate_valid_papers"]["features"]["paired_unit_exact_placement_fields"],
                         {"occurrences": 1, "files": 1, "papers": 1})

    def test_original_safe_receipt_authority(self):
        authority = acq.source_authority(BASE, BASE / "PROSPECT.md", acq.PROTOCOL_PIN, acq.LOCK_PIN)
        first = grammar.admit_parent(BASE / "source-format-54241456.safe.json", grammar.PARENT_PIN, authority,
                                     grammar.RIGHTS_PIN, grammar.SNAPSHOT_PIN)
        path = BASE / "grammar_diagnostic/grammar-54242528.safe.json"
        core = acq.strict_json(path.read_bytes())["original_syntax_replay"]
        self.assertEqual(first["syntax_pass_papers"], core["syntax_pass_papers"])
        result = addon.precedents(path, sha256(path.read_bytes()).hexdigest(), core)
        self.assertTrue(result["original_syntax_counts_replayed_exactly"])
        with self.assertRaisesRegex(acq.SourceStop, "prior_grammar_receipt_mismatch"):
            addon.precedents(path, sha256(path.read_bytes()).hexdigest(), {**core, "syntax_pass_papers": 120})


if __name__ == "__main__":
    unittest.main(verbosity=2)
