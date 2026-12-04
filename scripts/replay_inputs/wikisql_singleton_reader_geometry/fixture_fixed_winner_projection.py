"""Generated-only owner projection with the unchanged E641/SQLite census."""

from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from unittest.mock import patch

import fixed_winner_projection as projection
from fixture_singleton_train_census import fixture_database, put, table
import singleton_train_census as census
import source_graph


def rejects(action, expected):
    try:
        action()
    except ValueError as exc:
        assert str(exc) == expected, str(exc)
    else:
        raise AssertionError(f"incorrectly accepted {expected}")


def generate():
    fixtures = [table(f"invented{i:02d}") for i in range(48)]
    numbers, number_questions = table("numeric_out", numeric=True)
    numbers["types"][1] = "real"
    for row, number in zip(numbers["rows"], ("12.140", "24.250", "36.500"), strict=True):
        row[1] = Decimal(number)
    number_questions[0]["question"] = "WHAT OUTPUT MATCHES 1.5 TODAY"
    fixtures += [(numbers, number_questions), table("eligible_alt", title="shared winner"),
                 table("strong_preferred", title="shared winner", strong=True), table("not_admitted", title="before train"),
                 table("answer_echo", answer_echo=True)]
    raw_tables, raw_questions = put(fixtures)
    raw_questions.append({**number_questions[0], "question": number_questions[0]["question"].lower()})
    return raw_tables, raw_questions


def generate_graph(tables, questions):
    def project_table(raw, split):
        table_id = raw["id"]
        ref = source_graph.Ref(projection.PUBLISHER, split, table_id)
        parsed_table = projection.e641.Table.parse(raw)
        native_questions = [q["question"] for q in questions if q["table_id"] == table_id]
        return source_graph.identity_from_e641(projection.e641, parsed_table, ref, native_questions)

    now = tuple(project_table(raw, "train") for raw in tables)
    dev = project_table(table("prior_root", title="before train")[0], "dev")
    role = source_graph.Role("publisher-development", "complete", ("a" * 64,), 1, (dev.ref,),
                             dict.fromkeys(source_graph.KINDS, "complete"))
    return source_graph.audit(now, (dev,), (), (role,), required_roles=frozenset({role.name}),
                              candidate_refs=frozenset(row.ref for row in now),
                              lineage={"phase2_sha256": "b" * 64, "graph_registry_sha256": "c" * 64},
                              development_role=role.name)


def fixture():
    raw_tables, raw_questions = generate()
    graph = generate_graph(raw_tables, raw_questions)
    transport = {"admitted_member_seals": {"data/train.jsonl": {"bytes": 100, "sha256": "c" * 64}}}
    programs = {"invented-stage.py": "d" * 64}
    with closing(fixture_database(raw_tables)) as connection:
        by_table = {ref.table_id: root for ref, root in graph.component_by_current_ref.items()}
        count = census.census(raw_tables, raw_questions, connection, by_table, reserved_components=graph.reserved_components)
        assert count["verified_primary_complete_components"] == 49
        assert count["first_stop_counts"]["not_distinct_singleton_rows"] == 1
        assert count["first_stop_counts"]["answer_echo"] == 1
        expected = {"study": projection.STUDY, "protocol_sha256": projection.COUNT_PROTOCOL,
                    "train_member_seal_sha256": projection.MEMBER_SEAL, "source_role": "publisher_train",
                    "transport": transport, "source_history": graph.safe, "census": count, "programs": programs,
                    "worker_sha256": projection.WORKER_SHA256, **dict.fromkeys(projection.FALSE_FLAGS, False)}
        capacity = projection.seal.canonical(expected)
        with patch.object(projection, "CAPACITY_SHA256", sha256(capacity).hexdigest()), \
                patch.object(projection, "CAPACITY_COUNT", 49):
            def run(*, rows=raw_tables, questions=raw_questions, source_graph=graph, bytes_=capacity,
                    seals=transport, execution=programs):
                return projection.project_fixed_winners(rows, questions, connection, source_graph, capacity_bytes=bytes_,
                                                        transport=seals, programs=execution, worker_sha256=projection.WORKER_SHA256)

            projected = run()
            assert projected == run(rows=tuple(reversed(raw_tables)))
            assert len(projected) == 49 and len({row.component for row in projected}) == 49
            assert all(row.table.table_id not in {"eligible_alt", "strong_preferred", "not_admitted", "answer_echo"}
                       for row in projected)
            numeric, = (row for row in projected if row.table.table_id == "numeric_out")
            assert numeric.questions == ("WHAT OUTPUT MATCHES 1.5 TODAY", "What output matches 2.5 today")
            assert numeric.selected_column == 1 and numeric.target_rows == (0, 1)
            assert numeric.own_outputs == (Decimal("12.140"), Decimal("24.250"))
            assert [str(value) for value in numeric.own_outputs] == ["12.140", "24.250"]
            assert numeric.predicate_cells == ((0, 0), (1, 0)) and numeric.identical_question_shell
            assert numeric.table.rows[2][1] == Decimal("36.500")
            after = (tuple((row[0], numeric.own_outputs[1-i])) if i < 2 else row
                     for i, row in enumerate(numeric.table.rows))
            def canonical_cells(rows):
                return tuple(tuple(projection.e641.comparable(cell, kind) for cell, kind in zip(row, numeric.table.types, strict=True))
                             for row in rows)
            before, after = canonical_cells(numeric.table.rows), canonical_cells(after)
            assert all(projection.e641.direct_matches(before, program.predicates) ==
                       projection.e641.direct_matches(after, program.predicates) == frozenset({index})
                       for index, program in enumerate(numeric.typed_programs))
            assert numeric.priority == (True, projection.e641.digest(("kam-e641-pair-v1", "numeric_out",
                                                                     "what output matches 1.5 today", "what output matches 2.5 today")))

            with patch.object(projection, "candidate_from_winner", side_effect=AssertionError("projected before parity")):
                rejects(lambda: run(bytes_=capacity+b" "), "fixed-winner-aggregate-pin")
                rejects(lambda: run(seals={}), "fixed-winner-count-runtime-or-member-commitments")
                rejects(lambda: run(execution={}), "fixed-winner-count-runtime-or-member-commitments")
                rejects(lambda: run(questions=raw_questions[:-1]), "fixed-winner-full-aggregate-replay-drift")
                changed_map = dict(graph.component_by_current_ref)
                first = next(iter(changed_map))
                changed_map[first] = "0" * 64
                rejects(lambda: run(source_graph=replace(graph, component_by_current_ref=changed_map)),
                        "fixed-winner-typed-component-map-drift")
                changed_owner = deepcopy(graph.owner)
                changed_owner["components"][0]["current"][0][-1] = "wrong_source"
                rejects(lambda: run(source_graph=replace(graph, owner=changed_owner)), "fixed-winner-owner-graph-parity")


if __name__ == "__main__":
    fixture()
    print("Generated WikiSQL archive-bound winner projection, exact coordinate and no-substitution fixtures passed.")
