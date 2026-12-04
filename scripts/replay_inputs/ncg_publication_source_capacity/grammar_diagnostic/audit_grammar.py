"""Describe the failure shapes of a previously sealed NCG source snapshot."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import acquire_ncg as acq
import ncg_source_census as ncg


PARENT_PIN = "0c633f0214d8e3ad3825586576126cabe0f75c90831d7f03575154db989ea2f2"
ACQUIRE_PIN = "3370822c1061934905c6c74d22d90b678e657095184fcc302d2dcc4c640f2b6f"
CENSUS_PIN = "f65fa3aed073e825843059709395a7feefa38aeec5df9d377d052d16dd5542b5"
RIGHTS_PIN = "0dd6b92eff8a45cd53215ba7a065a4eacd4589e4a77d3d36562243d0110c9952"
SNAPSHOT_PIN = "8c6744012514e0abcb01799c0a709fdea9a14c98d52126fc00515b4fb85a6a6d"
STUDY = acq.STUDY + "-grammar-diagnostic-v1"
MAX_NODES_PER_FILE = 100_000
MAX_DEPTH = 128
GRAPH_STRICT_STOPS = {
    "invalid_json", "empty_graph_object", "graph_object_dictionary_shape", "graph_object_list_shape",
    "graph_node_shape", "empty_graph_role", "empty_information_unit",
}
FLAT_STRICT_STOPS = {
    "flat_statement_envelope", "flat_statement_arity", "empty_statement_table", "annotation_invalid_utf8",
}
COORDINATE_STOPS = {
    "native_unsafe_control", "native_invalid_utf8", "native_line_geometry", "annotation_invalid_utf8",
    "sentence_index_schema", "sentence_index_geometry", "empty_sentence_index", "phrase_field_schema",
    "phrase_sentence_or_span", "empty_phrase_surface", "empty_phrase_annotations", "phrase_convention_unresolved",
    "phrase_convention_ambiguous",
}


@dataclass(frozen=True)
class Object:
    pairs: tuple


NUMBER = object()
NONSTANDARD_NUMBER = object()
DECODER = json.JSONDecoder(object_pairs_hook=lambda pairs: Object(tuple(pairs)),
                           parse_int=lambda _: NUMBER, parse_float=lambda _: NUMBER,
                           parse_constant=lambda _: NONSTANDARD_NUMBER)


def coarse_type(value):
    if isinstance(value, Object):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, str):
        return "string"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if value is NUMBER:
        return "number"
    acq.require(value is NONSTANDARD_NUMBER, "unexpected_structural_json_type")
    return "nonstandard_number"


def count_bin(size):
    return ("empty", "one", "two")[size] if size < 3 else "three_plus"


def raw_json_class(error, text):
    msg = error.msg
    if text.startswith("\ufeff"):
        return "utf8_bom"
    if msg == "Extra data":
        try:
            DECODER.raw_decode(text, error.pos)
        except (ValueError, RecursionError):
            return "extra_unparsed_tail"
        return "extra_top_level_value"
    if text[:error.pos].rstrip().endswith(",") and text[error.pos:error.pos + 1] in {"]", "}"}:
        return "trailing_comma_before_container_end"
    classes = (
        ("Unterminated string", "unterminated_string"),
        ("Invalid control character", "invalid_literal_control"),
        ("Invalid \\escape", "invalid_string_escape"),
        ("Invalid \\u", "invalid_unicode_escape"),
        ("Expecting property name", "invalid_object_key_syntax"),
        ("Expecting value", "missing_or_invalid_value"),
        ("Expecting ',' delimiter", "missing_expected_comma"),
        ("Expecting ':' delimiter", "missing_expected_colon"),
    )
    return next((group for prefix, group in classes if msg.startswith(prefix)), "other_raw_json_syntax")


def bounded_ast(root, counts):
    stack = [(root, 0)]
    seen = 0
    while stack:
        value, depth = stack.pop()
        seen += 1
        if seen > MAX_NODES_PER_FILE or depth > MAX_DEPTH:
            counts["structural_measurement_cap"] += 1
            return False
        if isinstance(value, Object):
            keys = set()
            repeated = False
            for key, child in value.pairs:
                if key in keys:
                    repeated = True
                    counts["duplicate_member_occurrences"] += 1
                    counts["duplicate_known_evidence_member" if key == "from sentence"
                           else "duplicate_other_member"] += 1
                keys.add(key)
                if key == "from sentence":
                    counts["known_evidence_field_value_" + coarse_type(child)] += 1
                stack.append((child, depth + 1))
            if repeated:
                counts["objects_with_duplicate_members"] += 1
        elif isinstance(value, list):
            stack.extend((item, depth + 1) for item in value)
        elif value is NONSTANDARD_NUMBER:
            counts["nonstandard_json_constants"] += 1
    return True


def graph_shapes(root, counts):
    """Count positions in the registered grammar without adapting or interpreting edges."""
    stack = [("subject", root)]
    while stack:
        context, node = stack.pop()
        kind = coarse_type(node)
        if context == "subject":
            counts["subject_node_" + kind] += 1
            if isinstance(node, Object):
                ordinary = [child for name, child in node.pairs if name != "from sentence"]
                counts["subject_predicate_count_" + count_bin(len(ordinary))] += 1
                stack.extend(("predicate_value", child) for child in ordinary)
            continue

        counts["predicate_value_" + kind] += 1
        if isinstance(node, Object):
            counts["predicate_object_entry_count_" + count_bin(len(node.pairs))] += 1
            object_children = []
            other_children = 0
            known_evidence_children = 0
            for name, child in node.pairs:
                if isinstance(child, Object):
                    object_children.append(child)
                    continue
                if name == "from sentence":
                    position = "known_evidence_member"
                    known_evidence_children += 1
                else:
                    position = "ordinary_member"
                    other_children += 1
                counts["predicate_object_nonobject_" + position + "_" + coarse_type(child)] += 1
            if known_evidence_children or other_children:
                counts["predicate_object_with_nonobject_members"] += 1
                counts["predicate_object_missing_object_children" if not object_children
                       else "predicate_object_combines_object_and_nonobject_children"] += 1
                if known_evidence_children and not other_children:
                    counts["predicate_object_offenders_known_evidence_only"] += 1
                elif other_children and not known_evidence_children:
                    counts["predicate_object_offenders_ordinary_only"] += 1
                else:
                    counts["predicate_object_offenders_both_positions"] += 1
                if object_children and known_evidence_children == 1 and not other_children:
                    counts["predicate_object_known_evidence_and_otherwise_object_members"] += 1
            stack.extend(("subject", child) for child in object_children)
        elif isinstance(node, list):
            counts["predicate_array_length_" + count_bin(len(node))] += 1
            kinds = [coarse_type(item) for item in node]
            if kinds == ["string", "object"]:
                counts["predicate_array_exact_string_object_pair"] += 1
                stack.append(("subject", node[1]))
            elif node:
                if len(set(kinds)) == 1:
                    counts["predicate_array_homogeneous_" + kinds[0]] += 1
                else:
                    counts["predicate_array_heterogeneous_nonpair"] += 1
                stack.extend(("predicate_value", child) for child in node)


def json_features(packet):
    counts = Counter()
    try:
        text = packet.decode("utf-8", errors="strict")
    except UnicodeError:
        counts["json_decode_invalid_utf8"] += 1
        return counts
    try:
        root = DECODER.decode(text)
    except json.JSONDecodeError as error:
        counts["json_decode_" + raw_json_class(error, text)] += 1
        return counts
    except RecursionError:
        counts["json_decode_nesting_limit"] += 1
        return counts
    counts["root_shape_" + coarse_type(root)] += 1
    if not bounded_ast(root, counts):
        return counts
    # Duplicate records are measured as serialized. No last-write value is selected.
    counts["json_decoded_with_duplicate_members" if counts["duplicate_member_occurrences"]
           else "json_decoded_without_duplicate_members"] += 1
    graph_shapes(root, counts)
    return counts


def strict_status(packet, parser, allowed):
    try:
        parser(packet)
    except acq.SourceStop as exc:
        acq.require(str(exc) in allowed, "unregistered_original_parser_failure")
        return str(exc)
    except RecursionError:
        return "original_parser_recursion_limit"
    return "pass"


def flat_features(packet):
    counts = Counter()
    try:
        lines = packet.decode("utf-8", errors="strict").splitlines()
    except UnicodeError:
        return Counter({"flat_invalid_utf8": 1})
    for row in lines:
        line = row.strip()
        if not line:
            counts["flat_blank_rows"] += 1
        elif not line.startswith("(") or not line.endswith(")"):
            counts["flat_rows_missing_envelope"] += 1
        else:
            shapes = line[1:-1].split("||")
            if len(shapes) != 3:
                counts["flat_rows_wrong_field_count"] += 1
            elif not all(item.strip() for item in shapes):
                counts["flat_rows_with_empty_fields"] += 1
            else:
                counts["flat_rows_with_three_nonempty_fields"] += 1
    return counts


def graph_failure_breakdown(features, status):
    if status == "invalid_json":
        if features["json_decoded_with_duplicate_members"]:
            features["strict_invalid_json_refined_duplicate_members"] += 1
        else:
            failures = [key for key in features if key.startswith("json_decode_")]
            refined = failures[0].removeprefix("json_decode_") if len(failures) == 1 else "independent_unresolved"
            features["strict_invalid_json_refined_" + refined] += 1
    if status == "graph_object_dictionary_shape":
        known = features["predicate_object_offenders_known_evidence_only"]
        ordinary = features["predicate_object_offenders_ordinary_only"]
        mixed = features["predicate_object_offenders_both_positions"]
        if mixed or (known and ordinary):
            classes = "known_and_ordinary_positions"
        elif known:
            classes = "known_evidence_positions_only"
        elif ordinary:
            classes = "ordinary_positions_only"
        else:
            classes = "independent_unresolved"
        features["strict_dictionary_stop_observed_" + classes] += 1


class Scope:
    def __init__(self):
        self.papers = 0
        self.unit_files = Counter()
        self.events = Counter()
        self.files = Counter()
        self.paper_sets = defaultdict(set)

    def add(self, paper, units):
        self.papers += 1
        if units:
            self.paper_sets["papers_with_primary_units"].add(paper)
        for unit, file_kind, features in units:
            self.unit_files[unit + "_" + file_kind] += 1
            for feature, count in features.items():
                if count:
                    key = file_kind + "_" + feature
                    self.events[key] += count
                    self.files[key] += 1
                    self.paper_sets[key].add(paper)

    def safe(self):
        return {
            "papers": self.papers,
            "papers_with_primary_units": len(self.paper_sets["papers_with_primary_units"]),
            "files_by_unit_and_type": dict(sorted(self.unit_files.items())),
            "features": {
                key: {"occurrences": self.events[key], "files": self.files[key], "papers": len(self.paper_sets[key])}
                for key in sorted(self.events)
            },
        }


def describe(parts):
    overall = Scope()
    coordinate_pass = Scope()
    coordinate_excluded = Scope()
    defects_by_coordinate = Counter()
    for paper, files in sorted(parts.items()):
        try:
            ncg.paper_geometry(files)
        except acq.SourceStop as exc:
            acq.require(str(exc) in COORDINATE_STOPS, "unregistered_original_coordinate_failure")
            geometry_passed = False
        else:
            geometry_passed = True
        units = []
        document_failures = set()
        for unit, (raw_graph, raw_flat) in sorted(files["units"].items()):
            acq.require(unit in ncg.UNITS, "unexpected_nonprimary_diagnostic_unit")
            graphs = json_features(raw_graph)
            graph_status = strict_status(raw_graph, ncg.unit_edges, GRAPH_STRICT_STOPS)
            graphs["strict_" + graph_status] += 1
            graph_failure_breakdown(graphs, graph_status)
            flats = flat_features(raw_flat)
            flats["strict_" + strict_status(raw_flat, ncg.flat_statements, FLAT_STRICT_STOPS)] += 1
            units.extend([(unit, "graph", graphs), (unit, "flat", flats)])
            for kind, features in (("graph", graphs), ("flat", flats)):
                if not features["strict_pass"]:
                    document_failures.add(kind)
        overall.add(paper, units)
        scoped = coordinate_pass if geometry_passed else coordinate_excluded
        scoped.add(paper, units)
        affected = "_".join(sorted(document_failures)) if document_failures else "no_primary_file_failure"
        prefix = "coordinate_valid" if geometry_passed else "coordinate_excluded"
        defects_by_coordinate[prefix + "_" + affected] += 1

    return {
        "all_papers": overall.safe(),
        "coordinate_valid_papers": coordinate_pass.safe(),
        "coordinate_excluded_papers": coordinate_excluded.safe(),
        "paper_failure_partitions": dict(sorted(defects_by_coordinate.items())),
    }


def admit_parent(path, external_pin, authority, rights_pin, snapshot_pin):
    acq.require(external_pin == PARENT_PIN and rights_pin == RIGHTS_PIN and snapshot_pin == SNAPSHOT_PIN,
                "unexpected_parent_authority_pin")
    parent = acq.strict_json(acq.bounded(path, 12_000, external_pin))
    acq.require(isinstance(parent, dict) and set(parent) == {"acquisition", "syntax"}, "parent_receipt_envelope")
    acquisition = parent["acquisition"]
    syntax = parent["syntax"]
    for layer in (acquisition, syntax):
        for key, expected in {
            "protocol_sha256": authority.protocol_sha256, "lock_sha256": authority.lock_sha256,
            "allowlist_sha256": authority.allowlist_sha256, "papers_sha256": authority.papers_sha256,
            "rights_sha256": rights_pin, "snapshot_sha256": snapshot_pin,
        }.items():
            acq.require(layer.get(key) == expected, "parent_receipt_scope_mismatch")
    acq.require(acquisition.get("complete") is True and acquisition.get("all_blob_shas_exact") is True
                and acquisition.get("files") == 2_811 and acquisition.get("bytes") == 9_818_836
                and acquisition.get("study") == acq.STUDY + "-acquisition-v1"
                and syntax.get("study") == acq.STUDY + "-census-v1"
                and syntax.get("syntax_only") is True and syntax.get("advance") is False
                and syntax.get("source_capacity_reported") is False and syntax.get("model_executed") is False
                and syntax.get("no_cases_exported") is True and syntax.get("history_sha256") is None
                and syntax.get("identities_sha256") is None, "parent_acquisition_or_syntax_scope")
    acq.require(syntax.get("acquisition_code_sha256") == ACQUIRE_PIN == acq.digest(Path(acq.__file__).read_bytes())
                and syntax.get("census_code_sha256") == CENSUS_PIN == acq.digest(Path(ncg.__file__).read_bytes()),
                "original_parser_pin_mismatch")
    return syntax


def replay_prior(parts, prior):
    replay = ncg.census(parts, syntax_only=True)
    acq.require(all(prior.get(key) == value for key, value in replay.items()), "original_syntax_replay_mismatch")
    return replay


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
    args = parser.parse_args()
    try:
        authority = acq.source_authority(args.metadata, args.protocol, args.protocol_sha256, args.lock_sha256)
        rights = acq.admit_rights(args.rights, args.rights_sha256, authority)
        prior = admit_parent(args.prior_safe, args.prior_safe_sha256, authority, rights, args.snapshot_sha256)
        payloads = acq.verified_snapshot(args.owner_root, authority, rights, args.snapshot_sha256)
        parts = ncg.assemble(authority, payloads)
        replay = replay_prior(parts, prior)
        result = {
            "study": STUDY,
            "protocol_sha256": authority.protocol_sha256,
            "lock_sha256": authority.lock_sha256,
            "allowlist_sha256": authority.allowlist_sha256,
            "papers_sha256": authority.papers_sha256,
            "rights_sha256": rights,
            "snapshot_sha256": args.snapshot_sha256,
            "prior_syntax_safe_sha256": args.prior_safe_sha256,
            "original_acquisition_code_sha256": ACQUIRE_PIN,
            "original_census_code_sha256": CENSUS_PIN,
            "diagnostic_code_sha256": acq.digest(Path(__file__).read_bytes()),
            "verified_allowlisted_files": len(payloads),
            "verified_allowlisted_bytes": sum(map(len, payloads.values())),
            "original_syntax_counts_replayed_exactly": True,
            "original_syntax_replay": replay,
            "primary_graph_and_flat_structure": describe(parts),
            "annotations_repaired": False,
            "source_capacity_reported": False,
            "no_source_rows_exported": True,
            "model_executed": False,
        }
        print(acq.canonical(result).decode("ascii"), end="")
    except acq.SourceStop as exc:
        parser.exit(2, f"NCG grammar diagnostic stopped ({exc}).\n")
    except (OSError, KeyError, TypeError, UnicodeError):
        parser.exit(2, "NCG grammar diagnostic stopped (receipt or owner input I/O).\n")


if __name__ == "__main__":
    main()
