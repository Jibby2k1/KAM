"""Exercise source census ordering, SQLite worlds and handoff on invented data."""

from argparse import ArgumentParser
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from fixture_triad_layout import QUESTION, SELECTED_SCOPE, TARGET, make_table
from qualify import TOKENIZER, ordered_cell_edit, wsql_value
import qualify_triad as triad
from triad_layout import ORDERS


OPTIONS = ("Café District (East)", "Café District (West)", "Café District (North)")
RESERVATION_PIN = "a" * 64


def reject(operation, message):
    try:
        operation()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("invalid generated triad handoff accepted")


def create_native(db, table):
    name = triad.w.safe_table_name(table.table_id)
    db.execute(f'CREATE TABLE "{name}" (col0 text, col1 text, col2 text)')
    db.executemany(f'INSERT INTO "{name}" VALUES (?, ?, ?)',
                   [tuple(wsql_value(cell, kind) for cell, kind in zip(row, table.types, strict=True))
                    for row in table.rows])


def made_table(table_key):
    table, _ = make_table(OPTIONS, "text")
    table = ordered_cell_edit(table, 0, 2, f"monitor log {table_key[1]}")
    return replace(table, table_id=table_key[1])


def source_fixture(folder):
    components = [("test", f"invented_{index:02d}") for index in range(6)]
    order = sorted(components, key=triad.reserve.family_order, reverse=True)
    candidates = {root: (root,) for root in order}
    # The third family has two valid tables. Only its first table in the
    # original ordering may supply the accepted case.
    alternative = ("test", order[2][1] + "_member")
    candidates[order[2]] = (order[2], alternative)
    tables = {key: made_table(key) for members in candidates.values() for key in members}
    questions = {}
    with sqlite3.connect(folder / "test.db") as db:
        for index, (component, members) in enumerate(candidates.items()):
            for key in members:
                table = tables[key]
                if index != 1:
                    create_native(db, table)
                if index == 0:
                    continue
                annotation = triad.w.structured({"agg": 1 if index == 4 else 0, "sel": 1,
                                                "conds": [[0, 0, SELECTED_SCOPE]]}, table)
                examples = (f"{QUESTION} Use monitor log {component[1]}.",
                            f"{QUESTION} Check monitor log {component[1]}.")
                questions[key] = {triad.w.text_key(q): [(q, annotation)] for q in examples}
    return tables, questions, candidates


def check_scan(folder, tokenizer):
    tables, questions, candidates = source_fixture(folder)
    ranked = list(candidates)
    with patch.object(triad, "verify_world", wraps=triad.verify_world) as independently_verify:
        kept, visited, counts = triad.scan(folder, tables, questions, candidates, tokenizer, required=2)
    assert visited == ranked[:4] and [row.component for row in kept] == ranked[2:4]
    assert counts["families_without_qualified_case"] == 2
    assert counts["tables_without_author_questions"] == counts["native_table_parity_stop"] == 1
    assert counts["triad_candidate_pairs_inspected"] == 2 and independently_verify.call_count == 8
    assert counts["test_tables_inspected"] == 3
    for row in kept:
        key = min(candidates[row.component], key=lambda member: triad.population.frozen.ordering("table", member))
        question = min(questions[key], key=lambda text: triad.population.frozen.ordering("question", key, text))
        assert row.table_key == key and row.question_digest == triad.w.digest(("normalized_question", question))
        assert row.layout.width < triad.WIDTH_CAP and len(row.layout.worlds) == 4

    called = [call.args for call in independently_verify.call_args_list]
    for start in (0, 4):
        quartet = called[start:start + 4]
        assert all(args[3] == TARGET for args in quartet)
        assert [args[4] for args in quartet] == [*OPTIONS, OPTIONS[0]]
        before, to_b, to_c, placebo = [args[1] for args in quartet]
        assert before.rows[TARGET] == placebo.rows[TARGET]
        assert [(index, col) for index, (old, after) in enumerate(zip(before.rows, placebo.rows, strict=True))
                for col, (a, b) in enumerate(zip(old, after, strict=True)) if a != b] == [(16, 1), (18, 1)]
        assert to_b.rows[TARGET][1] == OPTIONS[1] and to_c.rows[TARGET][1] == OPTIONS[2]

    _, exhaustive, miss = triad.scan(folder, tables, questions, candidates, tokenizer, required=6)
    assert exhaustive == ranked and miss["author_program_stop"] == 2
    reject(lambda: triad.scan(folder, tables, questions, dict(reversed(list(candidates.items()))), tokenizer, required=2),
           "reverse family scan")
    return kept, (tables, questions, candidates)


def check_handoff(out, accepted):
    order_key, handle_key = bytes(range(32)), bytes(reversed(range(32)))
    sheets = triad.render_cases(accepted, order_key, handle_key)
    assert sheets == triad.render_cases(accepted, order_key, handle_key)
    assert sheets != triad.render_cases(accepted, handle_key, order_key)
    result = triad.source_lineage(RESERVATION_PIN) | {"status": "source-capacity-pass", "source_only": True,
        "model_evaluated": False, "qualified_independent_components": 2, "required_independent_components": 2,
        "selected_reserved_family_overlap": 0}
    pin, source_pin = triad.release_handoff(out, sheets, result, expected=2)
    handoff = out / "handoff"
    options = {"reservation_manifest_sha256": RESERVATION_PIN, "expected": 2}
    manifest = triad.admit_handoff(handoff, pin, **options)
    assert manifest["source_qualification_sha256"] == source_pin and not manifest["worker_contains_answer_orientation"]
    cases = triad.load_worker(handoff, pin, **options)
    ids = [case["id"] for case in cases]
    orientation = triad.load_owner(handoff, pin, ids, **options)
    for source, case, labels in zip(accepted, cases, orientation, strict=True):
        assert set(case) == {"id", "width", "question_start", "receiver", "evidence", "worlds"}
        assert {tuple(o) for o in labels["option_orders"]} == set(ORDERS)
        for world, owner in enumerate(labels["worlds"]):
            semantic = tuple(triad.ROLES).index(owner["role"])
            for slot, (order, expected) in enumerate(zip(labels["option_orders"], owner["expected"], strict=True)):
                original_slot = ORDERS.index(tuple(order))
                assert source.layout.worlds[semantic][original_slot] == tuple(case["worlds"][world][slot])
                assert source.layout.expected[semantic][original_slot] == expected
    assert all(row.component[1] not in json_text for row in accepted
               for json_text in ((handoff / triad.MANIFEST).read_text(), (handoff / triad.QUALIFICATION).read_text()))
    (handoff / "owner").rename(out / "isolated-owner")
    assert cases == triad.load_worker(handoff, pin, **options)
    reject(lambda: triad.admit_handoff(handoff, "0" * 64, **options), "changed bytes")
    broken = deepcopy(sheets)
    broken[2]["rows"][0]["worlds"][0]["expected"][0] = 3
    reject(lambda: triad.owner_rows(broken[2], ids), "owner orientation")


def check_miss(out, folder, tokenizer_path, fixtures):
    tables, questions, small = fixtures
    empty = {("test", f"unused_mock_{index:02d}"): (("test", f"unused_mock_{index:02d}"),) for index in range(42)}
    extended = small | empty
    groups = {name: [] for name in triad.reserve.GROUPS}
    groups["triad_pool"] = [triad.reserve.family_row(root, extended[root])
                            for root in sorted(extended, key=triad.reserve.family_order)]
    owner_key = out.parent / "fresh-key"
    owner_key.write_bytes(bytes(range(32)))
    owner_key.chmod(0o600)
    first = {"owner_order_key_sha256": "e" * 64, "tokenizer_sha256": TOKENIZER, "publisher_archive_sha256": "f" * 64,
             "publisher_revision": "generated"}
    second = {"owner_key_sha256": "d" * 64}
    manifest = {"group_sha256": {"triad_pool": "c" * 64}}

    @contextmanager
    def mock_population(_):
        yield folder, tables, questions, groups, first, second

    args = SimpleNamespace(out=out, reservation_bundle=out.parent, reservation_manifest_sha256=RESERVATION_PIN,
                           new_owner_key=owner_key, tokenizer=tokenizer_path)
    with (patch.object(triad.reserve, "load_reservation", return_value=(manifest, groups)),
          patch.object(triad.population, "verified_population", side_effect=mock_population)):
        result, status = triad.qualify(args)
    assert status == 2 and result["status"] == "source-capacity-miss"
    assert [file.name for file in out.iterdir()] == [triad.QUALIFICATION]
    safe = triad.reserve.read_pinned(out / triad.QUALIFICATION, result["source_qualification_sha256"])
    assert safe["visited_triad_components"] == 48 and safe["search_exhausted"]
    assert safe["qualified_independent_components"] == 3
    assert safe["model_evaluated"] is False and safe["source_only"] is True


def main():
    from tokenizers import Tokenizer

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    assert sha256(args.tokenizer.read_bytes()).hexdigest() == TOKENIZER
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    with TemporaryDirectory(prefix="invented-wikisql-triad-census-") as temporary:
        root = Path(temporary)
        source = root / "source"
        out, miss = root / "release", root / "miss"
        for path in (source, out, miss):
            path.mkdir(mode=0o700)
        accepted, fixtures = check_scan(source, tokenizer)
        check_handoff(out, accepted)
        check_miss(miss, source, args.tokenizer, fixtures)
    print("Verified reverse-source census, four independent SQLite checks per case, blind handoff and safe-only miss.")


if __name__ == "__main__":
    main()
