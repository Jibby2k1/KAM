#!/usr/bin/env python3
"""Invented SQL, table, and lexical examples for the original-winner census."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import fixture_e641 as old_fixture
import qualify_e641 as e641

from literal_pairs import audit_archive, characterize, load_original_questions, replay_winners, tokenize


def expected_stop(call, message):
    try:
        call()
    except ValueError as error:
        assert str(error) == f"wikisql-literal-pair-{message}", str(error)
    else:
        raise AssertionError(f"required stop missing: {message}")


def fixture():
    tables, queries = [], []

    def add(i, q1, q2, *, count_repeat=False, alternate_queries=(), duplicate_column=False, other_cell_alias=False):
        family = f"fake-{i}"
        a, b = str(i * 1000 + 1100), str(i * 1000 + 2200)
        first = int(a)
        grouped = f"{first:,}"
        rows = [["North", a, "blue"], ["South", b, "green"],
                ["Other", grouped if duplicate_column else str(i * 1000 + 9000), grouped if other_cell_alias else "red"]]
        if alternate_queries:
            rows = [["North", a, "blue"], ["North", str(first + 1), "pink"],
                    ["South", b, "green"], ["South", str(int(b) + 1), "purple"],
                    ["East", str(first + 2), "clear"], ["West", str(int(b) + 2), "cloudy"],
                    ["Other", str(i * 1000 + 9000), "red"]]
        tables.append(old_fixture.table(family, f"Invented article {i}", rows))
        first_question = q1.format(a=a, b=b) + f" session-{i}"
        current = [old_fixture.question(family, first_question, filters=[[0, 0, "North"]]),
                   old_fixture.question(family, q2.format(a=a, b=b) + f" session-{i}", filters=[[0, 0, "South"]])]
        if count_repeat:
            current.append(old_fixture.question(family, first_question.lower(), filters=[[0, 0, "North"]]))
        current.extend(old_fixture.question(family, q, filters=[[0, 0, value]]) for q, value in alternate_queries)
        queries.extend(current)

    add(1, "What result for ＮＯＲＴＨ today?", "What result for South today?", count_repeat=True)
    add(2, "What result for Northeast today?", "What result for South today?")
    add(3, "What for North instead of South now?", "What for South alone now?")
    add(4, "Was North then North again?", "Was South then discussed?")
    add(5, "Find the North field now", "Find the South field now", duplicate_column=True)
    add(6, "Which result for North was {a} previously?", "Which result for South was reported?")
    add(7, "What was spent for North that year?", "How did the South result differ that year?")
    add(8, "Read the North result now", "Read the South result now", other_cell_alias=True)
    add(9, "What did North report then?", "What did South report then?",
        alternate_queries=(("What did East say last?", "East"), ("What did West say last?", "West")))
    add(10, "What resulted for North?", "What resulted for South today?")
    assert tokenize(e641, "North?") == ("north?",)
    assert tokenize(e641, " ＮＯＲＴＨ  today? ") == ("north", "today?")
    assert e641.collision_value("1,000") == e641.collision_value("1000")
    assert tokenize(e641, "1,000") != tokenize(e641, "1000")
    with TemporaryDirectory(prefix="kam-wikisql-literal-pair-invented-") as temporary:
        directory = Path(temporary)
        db = directory / "invented.db"
        old_fixture.emit_db(db, tables)
        raw = {"data/dev.jsonl": old_fixture.line_bytes(queries),
               "data/dev.tables.jsonl": old_fixture.line_bytes(tables), "data/dev.db": db.read_bytes(),
               "data/test.db": b"invented ignored member deliberately not SQLite",
               "data/train.jsonl": b"invented ignored member deliberately not JSON"}
        archive = directory / "invented.tar.bz2"
        old_fixture.archive_members(archive, raw)
        lock = old_fixture.for_fixture(archive, questions=len(queries))
        sealed = e641.run(archive, lock)
        report = audit_archive(e641, archive, lock, sealed)
        assert audit_archive(e641, archive, lock, sealed) == report
        assert report["nested_fixed_winner_counts"] == {
            "e641_selected_components": 10, "one_typed_literal": 10, "distinct_singleton_rows": 9,
            "equality_filters": 9, "changed_filter_necessary": 9, "nonempty_distinct_outputs": 9,
            "unambiguous_question_literal": 5, "neither_answer_echoes_in_either_question": 4,
            "unique_select_column_answers": 3,
        }, report
        assert report["first_stop_counts"]["not_distinct_singleton_rows"] == 1
        assert report["first_stop_counts"]["literal_grounding"] == 4
        assert report["first_stop_counts"]["nonunique_answer_in_select_column"] == 1
        assert report["literal_and_echo_diagnostics"]["own_literal_missing"] == 2
        assert report["literal_and_echo_diagnostics"]["own_literal_multiple"] == 1
        assert report["literal_and_echo_diagnostics"]["sibling_literal_visible"] == 1
        assert report["stricter_sensitivities_among_primary_passes"] == {
            "identical_question_token_shell": 2, "unique_answer_across_all_displayed_table_cells": 2,
            "both_shell_and_whole_table_uniqueness": 1}
        assert report["engineering_design_source_floor"] == 24 and report["engineering_design_count_pass"] is False
        assert report["model_executed"] is False and report["tokenizer_or_prompt_geometry_checked"] is False
        assert b"Invented article" not in e641.canonical(report) and b"What result for" not in e641.canonical(report)
        private = directory / "exact-replay"
        private.mkdir()
        traversal = e641.verified_member_stream(archive, private, lock)
        assert traversal["excluded_members_decoded_as_records"] == 0
        _, winners = replay_winners(e641, private, lock)
        kept = load_original_questions(e641, private, lock, winners)
        assert kept["fake-1", "what result for north today? session-1"].raw == "What result for ＮＯＲＴＨ today? session-1"
        assert winners["fake-9"].parent_summary["strong"] is True
        assert characterize(e641, winners, kept)["nested_fixed_winner_counts"] == report["nested_fixed_winner_counts"]
        altered = deepcopy(sealed)
        altered["counts"]["selected_strict"] += 1
        expected_stop(lambda: audit_archive(e641, archive, lock, altered), "full-e641-parent-receipt-parity")
        altered = deepcopy(sealed)
        altered["transport"]["expanded_bytes"] += 1
        expected_stop(lambda: audit_archive(e641, archive, lock, altered), "full-e641-parent-receipt-parity")
    return report


if __name__ == "__main__":
    result = fixture()
    print(e641.canonical(result).decode())
