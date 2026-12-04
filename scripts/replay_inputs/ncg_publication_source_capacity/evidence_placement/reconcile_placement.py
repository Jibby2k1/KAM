"""Compare documented NCG evidence placement without modifying source annotations."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path

import acquire_ncg as acq
import audit_grammar as grammar
import ncg_source_census as ncg


PRIOR_GRAMMAR_PIN = "bf51d1368a04a598842da412d8922782e95d89090fbf3ae6079e318177789b30"
GRAMMAR_CODE_PIN = "43a74833a4b168fbc0065dd9f72fb61ece5b7705a952c4c8e52b3fbd40e03185"
STUDY = acq.STUDY + "-documented-evidence-placement-v1"
EVIDENCE = "from sentence"
ORDERS = tuple(permutations(range(3)))


@dataclass(frozen=True, repr=False)
class Anchor:
    field_path: tuple
    scope_path: tuple
    text: str


@dataclass(frozen=True, repr=False)
class Edge:
    triple: tuple
    object_path: tuple
    subject_path: tuple
    predicate_path: tuple
    legacy_evidence: tuple


@dataclass(frozen=True, repr=False)
class Placement:
    edge: Edge
    anchor: Anchor
    flat_statement_ordinal: int
    sentence_ordinal: int
    token_spans: tuple
    byte_spans: tuple

    def physical_location(self):
        return self.sentence_ordinal, tuple(sorted(self.token_spans))


def interpret(raw):
    """Read original graph paths with one documented extra evidence-field placement."""
    root = acq.strict_json(raw)
    edges = []
    anchors = []

    def objects(value, path):
        acq.require(len(path) <= 160, "internal_path_limit")
        if isinstance(value, str):
            acq.require(ncg.squash(value), "empty_graph_object")
            return [(value, None, path, None, False)]
        if isinstance(value, dict):
            mixed = isinstance(value.get(EVIDENCE), str)
            ordinary = [(name, child) for name, child in value.items() if not (mixed and name == EVIDENCE)]
            acq.require(all(isinstance(child, dict) for _, child in ordinary),
                        "ordinary_object_map_value_not_object")
            if mixed:
                acq.require(ordinary, "evidence_map_without_object_branches")
                anchors.append(Anchor(path + (EVIDENCE,), path, value[EVIDENCE]))
            return [(name, child, path + (name,), path + (name,), False) for name, child in ordinary]
        acq.require(isinstance(value, list) and value, "graph_object_list_shape")
        if len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], dict):
            return [(value[0], value[1], path + (0,), path + (1,), True)]
        return [child for index, item in enumerate(value) for child in objects(item, path + (index,))]

    def visit(node, subject, subject_path, depth):
        acq.require(isinstance(node, dict) and depth <= 40, "graph_node_shape")
        outgoing = []
        for predicate, value in node.items():
            if predicate != EVIDENCE:
                predicate_path = subject_path + (predicate,)
                outgoing.extend((predicate, predicate_path, *choice) for choice in objects(value, predicate_path))
        parent_field = subject_path + (EVIDENCE,)
        for predicate, predicate_path, tail, child, object_path, child_path, explicit_pair in outgoing:
            acq.require(all(isinstance(value, str) and ncg.squash(value) for value in (subject, predicate, tail)),
                        "empty_graph_role")
            attached = {}
            if EVIDENCE in node and len(outgoing) == 1:
                attached[parent_field] = node[EVIDENCE]
            if child is not None and EVIDENCE in child and (explicit_pair or child.keys() == {EVIDENCE}):
                attached[child_path + (EVIDENCE,)] = child[EVIDENCE]
            edges.append(Edge(tuple(map(ncg.squash, (subject, predicate, tail))), object_path, subject_path,
                              predicate_path, tuple(attached.items())))
            if child is not None:
                visit(child, tail, child_path, depth + 1)

    visit(root, "Contribution", (), 0)
    acq.require(edges, "empty_information_unit")
    acq.require(len({edge.object_path for edge in edges}) == len(edges)
                and len({anchor.field_path for anchor in anchors}) == len(anchors), "nonunique_json_provenance")
    return tuple(edges), tuple(anchors)


def flat_occurrences(raw):
    first = ncg.flat_statements(raw)
    counts = defaultdict(list)
    for ordinal, line in enumerate(ncg.annotation_lines(raw)):
        triple = tuple(ncg.squash(value) for value in line[1:-1].split("||"))
        counts[triple].append(ordinal)
    acq.require({triple: positions[0] for triple, positions in counts.items()} == first,
                "legacy_flat_serialization_drift")
    return counts


def contained(path, ancestor):
    return len(path) >= len(ancestor) and path[:len(ancestor)] == ancestor


def literal_occurrences(words, surface):
    phrase = tuple(surface.split())
    width = len(phrase)
    return [(i, i + width) for i in range(len(words) - width + 1) if words[i:i + width] == phrase]


def distinct_placement_exists(groups):
    # For an ordering of three independent intervals, earliest available finish is sufficient.
    for roles in ORDERS:
        tail = 0
        for role in roles:
            stop = min((end for start, end in groups[role] if start >= tail), default=None)
            if stop is None:
                break
            tail = stop
        else:
            return True
    return False


def lexical_candidates(words, edges):
    cached = {}
    matched = []
    for edge in edges:
        groups = []
        for role in edge.triple:
            if role not in cached:
                cached[role] = literal_occurrences(words, role)
            groups.append(cached[role])
        if distinct_placement_exists(groups):
            matched.append(edge)
    return matched


def placement_for(anchor, scope, flat, geometry, line_index, graph_labels_reconciled):
    if not isinstance(anchor.text, str) or not ncg.squash(anchor.text):
        return None, "empty_evidence_field"
    if len(anchor.text.splitlines()) != 1:
        return None, "multiline_field_unavailable"
    text = ncg.squash(anchor.text)
    physical = line_index.get(text, ())
    if len(physical) != 1:
        return None, "evidence_line_not_unique"
    index = physical[0]
    lines, marked, phrases = geometry
    if index not in marked:
        return None, "evidence_line_not_marked"
    native = lines[index]
    words = tuple(native.span(i, i + 1) for i in range(len(native.words)))
    candidates = lexical_candidates(words, scope)
    if not candidates:
        return None, "no_scope_edge_literal_footprint"
    if len(candidates) != 1:
        return None, "competing_scope_edge_paths"
    edge = candidates[0]
    if not graph_labels_reconciled:
        return None, "whole_file_graph_flat_label_disagreement"
    positions = flat.get(edge.triple, ())
    if len(positions) != 1:
        return None, "flat_edge_occurrence_not_unique"
    if any(not isinstance(known, str) or ncg.squash(known) != text for _, known in edge.legacy_evidence):
        return None, "conflicting_legacy_attachment"
    groups = [[span for span in sorted(phrases.get(index, ())) if ncg.squash(native.span(*span)) == role]
              for role in edge.triple]
    if not all(len(group) == 1 for group in groups):
        return None, "exact_phrase_annotation_not_unique"
    if not distinct_placement_exists(groups):
        return None, "exact_phrase_annotations_overlap"
    spans = tuple(group[0] for group in groups)
    return Placement(edge, anchor, positions[0], index + 1, spans, tuple(native.byte_span(*pair) for pair in spans)), None


def reconcile(edges, anchors, flat, geometry):
    """Resolve placements within the exact original source coordinates, in memory."""
    counts = Counter(documented_evidence_fields=len(anchors))
    graph_labels_reconciled = {edge.triple for edge in edges} == set(flat)
    if geometry is None:
        counts["unavailable_coordinate_exclusion"] += len(anchors)
        return (), counts
    lines, _, _ = geometry
    line_index = defaultdict(list)
    for index, line in enumerate(lines):
        line_index[ncg.squash(line.text)].append(index)
    proposals = []
    for anchor in anchors:
        scope = [edge for edge in edges if contained(edge.object_path, anchor.scope_path)]
        acq.require(scope, "documented_evidence_scope_missing")
        placed, reason = placement_for(anchor, scope, flat, geometry, line_index, graph_labels_reconciled)
        if placed is None:
            counts["unavailable_" + reason] += 1
        else:
            proposals.append(placed)

    by_path = defaultdict(set)
    by_location = defaultdict(set)
    for placement in proposals:
        path = placement.edge.object_path
        location = placement.physical_location()
        by_path[path].add(location)
        by_location[location].add(path)
    accepted = []
    for placement in proposals:
        if len(by_path[placement.edge.object_path]) != 1:
            counts["unavailable_competing_evidence_locations_for_edge"] += 1
        elif len(by_location[placement.physical_location()]) != 1:
            counts["unavailable_competing_paths_for_evidence_location"] += 1
        else:
            accepted.append(placement)
    counts["exact_placement_fields"] = len(accepted)
    counts["exact_placement_edge_paths"] = len({value.edge.object_path for value in accepted})
    acq.require(sum(n for key, n in counts.items() if key.startswith("unavailable_")) + len(accepted) == len(anchors),
                "evidence_field_accounting")
    return tuple(accepted), counts


ADDON_STOPS = {
    "internal_path_limit", "empty_graph_object", "ordinary_object_map_value_not_object",
    "evidence_map_without_object_branches", "graph_object_list_shape", "graph_node_shape",
    "empty_graph_role", "empty_information_unit",
}


def one_unit(raw_graph, raw_flat, geometry):
    old_graph = grammar.strict_status(raw_graph, ncg.unit_edges, grammar.GRAPH_STRICT_STOPS)
    old_flat = grammar.strict_status(raw_flat, ncg.flat_statements, grammar.FLAT_STRICT_STOPS)
    counts = Counter({"original_graph_" + old_graph: 1, "original_flat_" + old_flat: 1})
    if old_graph not in {"pass", "graph_object_dictionary_shape"}:
        counts["addon_closed_original_" + old_graph] += 1
        return counts
    try:
        edges, anchors = interpret(raw_graph)
    except acq.SourceStop as exc:
        acq.require(old_graph != "pass" and str(exc) in ADDON_STOPS, "legacy_graph_parity_failure")
        counts["addon_structure_unavailable_" + str(exc)] += 1
        return counts
    if old_graph == "pass":
        acq.require(not anchors and [edge.triple for edge in edges] ==
                    [triple for triple, _, _ in ncg.unit_edges(raw_graph)], "legacy_graph_parity_failure")
        counts["legacy_ordered_triples_exact"] += 1
        return counts
    acq.require(anchors, "new_structure_without_documented_field")
    counts["addon_documented_structure_parsed"] += 1
    counts["addon_graph_edge_occurrences"] += len(edges)
    counts["addon_graph_edge_labels"] += len({edge.triple for edge in edges})
    if old_flat != "pass":
        counts["documented_evidence_fields"] += len(anchors)
        counts["unavailable_flat_serialization"] += len(anchors)
        return counts
    flat = flat_occurrences(raw_flat)
    graph_labels = {edge.triple for edge in edges}
    flat_labels = set(flat)
    counts["flat_labels_also_in_graph"] += len(flat_labels & graph_labels)
    counts["flat_labels_absent_from_graph"] += len(flat_labels - graph_labels)
    counts["graph_labels_absent_from_flat"] += len(graph_labels - flat_labels)
    counts["new_structure_exact_flat_label_set" if graph_labels == flat_labels
           else "new_structure_flat_label_set_disagrees"] += 1
    _, placements = reconcile(edges, anchors, flat, geometry)
    counts.update(placements)
    return counts


def measure(parts):
    overall = grammar.Scope()
    coordinate_valid = grammar.Scope()
    coordinate_excluded = grammar.Scope()
    paper_parts = Counter()
    for directory, files in sorted(parts.items()):
        try:
            lines, marked, _, phrases, _ = ncg.paper_geometry(files)
            geometry = lines, marked, phrases
        except acq.SourceStop as exc:
            acq.require(str(exc) in grammar.COORDINATE_STOPS, "unregistered_original_coordinate_failure")
            geometry = None
        units = []
        for unit, (raw_graph, raw_flat) in sorted(files["units"].items()):
            acq.require(unit in ncg.UNITS, "unexpected_nonprimary_diagnostic_unit")
            units.append((unit, "paired_unit", one_unit(raw_graph, raw_flat, geometry)))
        overall.add(directory, units)
        scoped = coordinate_valid if geometry is not None else coordinate_excluded
        scoped.add(directory, units)
        counts = sum((entry for _, _, entry in units), Counter())
        prefix = "coordinate_valid" if geometry is not None else "coordinate_excluded"
        if not counts["original_graph_graph_object_dictionary_shape"]:
            category = "no_original_dictionary_stop_file"
        elif counts["addon_documented_structure_parsed"] != counts["original_graph_graph_object_dictionary_shape"]:
            category = "at_least_one_original_dictionary_stop_file_still_unparsed"
        elif counts["exact_placement_fields"]:
            category = "all_original_dictionary_stop_files_parsed_and_some_placements_exact"
        else:
            category = "all_original_dictionary_stop_files_parsed_without_exact_placements"
        paper_parts[prefix + "_" + category] += 1
    return {
        "all_papers": overall.safe(), "coordinate_valid_papers": coordinate_valid.safe(),
        "coordinate_excluded_papers": coordinate_excluded.safe(), "paper_partitions": dict(sorted(paper_parts.items())),
    }


def precedents(path, external_pin, syntax):
    acq.require(external_pin == PRIOR_GRAMMAR_PIN, "unexpected_grammar_diagnostic_commitment")
    prior = acq.strict_json(acq.bounded(path, 72_000, external_pin))
    acq.require(prior.get("study") == grammar.STUDY
                and prior.get("diagnostic_code_sha256") == GRAMMAR_CODE_PIN == acq.digest(Path(grammar.__file__).read_bytes())
                and prior.get("prior_syntax_safe_sha256") == grammar.PARENT_PIN
                and prior.get("snapshot_sha256") == grammar.SNAPSHOT_PIN
                and prior.get("rights_sha256") == grammar.RIGHTS_PIN
                and prior.get("original_syntax_counts_replayed_exactly") is True
                and prior.get("annotations_repaired") is False and prior.get("source_capacity_reported") is False
                and prior.get("original_syntax_replay") == syntax, "prior_grammar_receipt_mismatch")
    return prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--rights", type=Path, required=True)
    parser.add_argument("--rights-sha256", required=True)
    parser.add_argument("--owner-root", type=Path, required=True)
    parser.add_argument("--snapshot-sha256", required=True)
    parser.add_argument("--prior-safe", type=Path, required=True)
    parser.add_argument("--prior-safe-sha256", required=True)
    parser.add_argument("--prior-grammar-safe", type=Path, required=True)
    parser.add_argument("--prior-grammar-safe-sha256", required=True)
    args = parser.parse_args()
    try:
        authority = acq.source_authority(args.metadata, args.protocol, args.protocol_sha256, args.lock_sha256)
        rights = acq.admit_rights(args.rights, args.rights_sha256, authority)
        prior = grammar.admit_parent(args.prior_safe, args.prior_safe_sha256, authority, rights, args.snapshot_sha256)
        core = {key: prior[key] for key in (
            "papers", "syntax_pass_papers", "observed_offset_profiles", "syntax_stop_by_reason", "syntax_only",
            "paper_coordinate_exclusions_by_reason", "no_cases_exported", "model_executed", "advance", "stage",
            "source_capacity_reported",
        )}
        prior_grammar = precedents(args.prior_grammar_safe, args.prior_grammar_safe_sha256, core)
        payloads = acq.verified_snapshot(args.owner_root, authority, rights, args.snapshot_sha256)
        parts = ncg.assemble(authority, payloads)
        original = grammar.replay_prior(parts, prior)
        acq.require(grammar.describe(parts) == prior_grammar["primary_graph_and_flat_structure"],
                    "original_grammar_aggregate_replay_mismatch")
        result = {
            "study": STUDY, "protocol_sha256": authority.protocol_sha256, "lock_sha256": authority.lock_sha256,
            "allowlist_sha256": authority.allowlist_sha256, "papers_sha256": authority.papers_sha256,
            "rights_sha256": rights, "snapshot_sha256": args.snapshot_sha256,
            "prior_syntax_safe_sha256": args.prior_safe_sha256,
            "prior_grammar_safe_sha256": args.prior_grammar_safe_sha256,
            "addon_code_sha256": acq.digest(Path(__file__).read_bytes()),
            "original_syntax_replay_exact": True, "original_grammar_replay_exact": True,
            "original_syntax_replay": original, "evidence_placement_reconciliation": measure(parts),
            "annotations_repaired": False, "source_capacity_reported": False, "advance": False,
            "no_source_rows_exported": True, "model_executed": False,
        }
        print(acq.canonical(result).decode("ascii"), end="")
    except acq.SourceStop as exc:
        parser.exit(2, f"NCG placement reconciliation stopped ({exc}).\n")
    except (OSError, KeyError, TypeError, UnicodeError):
        parser.exit(2, "NCG placement reconciliation stopped (receipt or owner input I/O).\n")


if __name__ == "__main__":
    main()
