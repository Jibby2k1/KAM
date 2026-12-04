"""Owner-memory projection of unchanged WikiSQL train singleton census winners."""

from dataclasses import dataclass
from hashlib import sha256
import json

import literal_pairs
import qualify_e641 as e641
import seal_train_members as seal
import singleton_train_census as census
import source_graph


CAPACITY_SHA256 = "068c765b7105fff5d627f58676d8e4f76f54530368c8576648d87c56322f7cbe"
CAPACITY_COUNT = 143
COUNT_PROTOCOL = "186f7c6102eefb590de1df7945deea40283424482ba607e4ec8ff8d919a6c99c"
MEMBER_SEAL = "a18da5a212a53db471cdce04545cb073f5daa11d56c0e76b52f3d566c921365d"
WORKER_SHA256 = "039a3b29a4668eb8d6ce1ad2115692a1157beac5d6f32621c3262c018a4218b5"
STUDY = "kam-wikisql-publisher-train-singleton-source-result-v1"
PUBLISHER = "wikisql"
FALSE_FLAGS = ("official_test_members_decoded", "earlier_scores_opened", "role_assigned",
               "model_executed", "source_or_identifiers_exported")
SAFE_FIELDS = frozenset(("study", "protocol_sha256", "train_member_seal_sha256", "source_role", "transport",
                         "source_history", "census", "programs", "worker_sha256", *FALSE_FLAGS))


def require(condition, cause):
    if not condition:
        raise ValueError(cause)


@dataclass(frozen=True)
class ProjectedCandidate:
    component: str
    priority: tuple[bool, str]
    table: e641.Table
    questions: tuple[str, str]
    selected_column: int
    target_rows: tuple[int, int]
    predicate_cells: tuple[tuple[int, int], tuple[int, int]]
    own_outputs: tuple[object, object]
    identical_question_shell: bool
    whole_table_answer_unique: bool
    typed_programs: tuple[e641.Program, e641.Program]


def authenticate_capacity(capacity_bytes):
    """Verify the public aggregate bytes and their source-only decision before touching rows."""
    require(type(capacity_bytes) is bytes and 0 < len(capacity_bytes) <= 128_000
            and sha256(capacity_bytes).hexdigest() == CAPACITY_SHA256, "fixed-winner-aggregate-pin")
    frozen = json.loads(capacity_bytes)
    require(set(frozen) == SAFE_FIELDS and seal.canonical(frozen) == capacity_bytes
            and frozen["study"] == STUDY and frozen["source_role"] == "publisher_train"
            and frozen["protocol_sha256"] == COUNT_PROTOCOL and frozen["train_member_seal_sha256"] == MEMBER_SEAL
            and frozen["worker_sha256"] == WORKER_SHA256 and all(frozen[key] is False for key in FALSE_FLAGS),
            "fixed-winner-aggregate-source-lineage")
    count = frozen["census"]
    require(count["study"] == census.STUDY and count["status"] == "source-capacity-pass"
            and count["verified_primary_complete_components"] == CAPACITY_COUNT
            and count["registered_source_floor"] == census.FLOOR
            and count["fixed_winner_selected_before_singleton_screen"] is True
            and count["candidate_or_role_issued"] is False, "fixed-winner-aggregate-capacity-decision")
    return frozen


def verified_component_mapping(graph, frozen_history):
    """Tie maps consumed by the chooser to the exact original committed owner graph."""
    require(isinstance(graph, source_graph.GraphResult) and graph.safe == frozen_history
            and graph.owner["lineage"] == graph.safe["lineage"] and graph.owner["role_or_evaluation_authorized"] is False
            and source_graph.digest(graph.owner) == frozen_history["owner_refs_sha256"], "fixed-winner-owner-graph-parity")
    from_owner, reserved = {}, set()
    roots = set()
    for item in graph.owner["components"]:
        root = item["component"]
        require(source_graph.is_sha(root) and root not in roots, "fixed-winner-duplicate-component-root")
        roots.add(root)
        disposition = item["disposition"]
        require(disposition in ("excluded_named_history", "retained_in_known_history_scope"),
                "fixed-winner-unknown-history-disposition")
        if disposition == "excluded_named_history":
            reserved.add(root)
        for publisher, split, table_id in item["current"]:
            ref = source_graph.Ref(publisher, split, table_id)
            require(ref.publisher == PUBLISHER and ref.split == "train" and ref not in from_owner,
                    "fixed-winner-invalid-current-table-reference")
            from_owner[ref] = root
    require(from_owner and from_owner == graph.component_by_current_ref and reserved == graph.reserved_components,
            "fixed-winner-typed-component-map-drift")
    return {ref.table_id: root for ref, root in from_owner.items()}, frozenset(reserved)


def replay_public_aggregate(tables, questions, connection, by_table, reserved, graph, *, transport, programs,
                            worker_sha256, frozen, capacity_bytes):
    require(transport == frozen["transport"] and programs == frozen["programs"] and worker_sha256 == WORKER_SHA256,
            "fixed-winner-count-runtime-or-member-commitments")
    count = census.census(tables, questions, connection, by_table, reserved_components=reserved)
    public = {"study": STUDY, "protocol_sha256": COUNT_PROTOCOL, "train_member_seal_sha256": MEMBER_SEAL,
              "source_role": "publisher_train", "transport": transport, "source_history": graph.safe, "census": count,
              "programs": programs, "worker_sha256": worker_sha256, **dict.fromkeys(FALSE_FLAGS, False)}
    require(seal.canonical(public) == capacity_bytes, "fixed-winner-full-aggregate-replay-drift")
    return count


def candidate_from_winner(component, winner, questions, screen):
    first, second = winner.first, winner.second
    pair_questions = tuple(questions[winner.table.table_id, endpoint.question].raw for endpoint in (first, second))
    require(all(e641.text_key(raw) == endpoint.question for raw, endpoint in zip(pair_questions, (first, second), strict=True)),
            "fixed-winner-original-question-rejoin")
    target_rows = tuple(next(iter(endpoint.result_rows)) for endpoint in (first, second))
    selected_column = first.program.column
    slot = literal_pairs.changed_index(winner)
    predicate_column = first.program.predicates[slot][0]
    require(all(len(endpoint.result_rows) == 1 for endpoint in (first, second)) and target_rows[0] != target_rows[1]
            and selected_column == second.program.column and selected_column != predicate_column
            and all(selected_column not in {column for column, _, _ in item.program.predicates}
                    for item in (first, second))
            and 0 <= selected_column < len(winner.table.header) and 0 <= predicate_column < len(winner.table.header)
            and all(0 <= row < len(winner.table.rows) for row in target_rows), "fixed-winner-predicate-coordinate-parity")
    expected_priority = (not winner.parent_summary["strong"], e641.digest(("kam-e641-pair-v1", winner.table.table_id,
                                                                          first.question, second.question)))
    require(winner.priority == expected_priority, "fixed-winner-original-ordering-parity")
    outputs = literal_pairs.answer_cells(winner)
    require(outputs == tuple(winner.table.rows[index][selected_column] for index in target_rows),
            "fixed-winner-own-answer-coordinate-parity")
    sensitivity = screen["stricter_sensitivities_among_primary_passes"]
    return ProjectedCandidate(component, winner.priority, winner.table, pair_questions, selected_column, target_rows,
                              tuple((row, predicate_column) for row in target_rows), outputs,
                              bool(sensitivity["identical_question_token_shell"]),
                              bool(sensitivity["unique_answer_across_all_displayed_table_cells"]),
                              (first.program, second.program))


def project_fixed_winners(raw_tables, raw_questions, connection, graph, *, capacity_bytes, transport, programs, worker_sha256):
    """Return the exact original primary-complete cases after a complete safe aggregate replay.

    Caller binds the immutable SQLite database, in-memory source records and stage program digests
    independently. Nothing here reads an archive, tokenizes text or opens an outcome.
    """
    frozen = authenticate_capacity(capacity_bytes)
    by_table, reserved = verified_component_mapping(graph, frozen["source_history"])
    raw_tables, raw_questions = tuple(raw_tables), tuple(raw_questions)
    count = replay_public_aggregate(raw_tables, raw_questions, connection, by_table, reserved, graph,
                                   transport=transport, programs=programs, worker_sha256=worker_sha256,
                                   frozen=frozen, capacity_bytes=capacity_bytes)
    tables, questions, first_surfaces, _ = census._admit_rows(raw_tables, raw_questions)
    winners, counts, stops, arity = census._select_winners(connection, tables, questions, by_table, reserved)
    require(set(winners).isdisjoint(reserved) and count["e641_ordering_baseline"] ==
            {"counts": counts, "endpoint_stop_reasons": stops, "selected_pair_output_arity": arity},
            "fixed-winner-selection-replay-drift")
    original = census._rejoin_winners(winners, first_surfaces)
    verified, screen = census._attrition(winners, original)
    require(verified == CAPACITY_COUNT and all(count[key] == value for key, value in screen.items()),
            "fixed-winner-singleton-replay-drift")
    projected = []
    for component, winner in winners.items():
        per_pair = literal_pairs.characterize(e641, {component: winner}, original)
        if per_pair["nested_fixed_winner_counts"][literal_pairs.STEPS[-1]] == 1:
            projected.append(candidate_from_winner(component, winner, original, per_pair))
    require(len(projected) == CAPACITY_COUNT and len({row.priority for row in projected}) == CAPACITY_COUNT,
            "fixed-winner-projection-count-or-priority-collision")
    require({"identical_question_token_shell": sum(row.identical_question_shell for row in projected),
             "unique_answer_across_all_displayed_table_cells": sum(row.whole_table_answer_unique for row in projected),
             "both_shell_and_whole_table_uniqueness": sum(
                 row.identical_question_shell and row.whole_table_answer_unique for row in projected)} ==
            count["stricter_sensitivities_among_primary_passes"], "fixed-winner-projected-sensitivity-parity")
    return tuple(projected)
