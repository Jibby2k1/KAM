"""Generated checks with immutable-in-use SQLite and invented source rows only."""

from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch

import qualify_e641 as e641
from singleton_train_census import census


def table(name, *, strong=False, title=None, numeric=False, answer_echo=False):
    if numeric:
        labels = ("1.5", "2.5", "3.5")
        cell_labels = tuple(map(Decimal, labels))
    else:
        labels = (f"rose{name}", f"pear{name}", f"berry{name}")
        cell_labels = labels
    count = 2 if strong else 1
    rows = [[cell_labels[side], f"payload{name}{side}{index}"]
            for side in range(2) for index in range(count)]
    rows.append([cell_labels[2], f"payload{name}background"])
    data = {"id": name, "header": ["Category", "Answer"], "types": ["real" if numeric else "text", "text"],
            "page_title": title or f"article {name}", "rows": rows}
    raw = [{"table_id": name, "question": f"What output matches {labels[side]} today",
            "sql": {"agg": 0, "sel": 1, "conds": [[0, 0, labels[side]]]}} for side in range(2)]
    if answer_echo:
        raw[1]["question"] += " " + rows[0][1]
    return data, raw


def fixture_database(tables):
    db = sqlite3.connect(":memory:")
    for item in tables:
        name = e641.safe_table_name(item["id"])
        types = item["types"]
        columns = ", ".join(f"col{index} {kind}" for index, kind in enumerate(types))
        db.execute(f'CREATE TABLE "{name}" ({columns})')
        db.executemany(f'INSERT INTO "{name}" VALUES (?, ?)',
                       [[float(v) if type(v) is Decimal else v for v in row] for row in item["rows"]])
    db.commit()
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA query_only=ON")
    return db


def put(entries):
    return [t for t, _ in entries], [q for _, rows in entries for q in rows]


class CensusFixture(unittest.TestCase):
    def test_exact_48_floor_and_opaque_only_safe_release(self):
        tables, queries = put([table(f"fixture{index}") for index in range(48)])
        # Add one exact alias in the existing normalized group rather than a new endpoint.
        queries.append({**queries[0], "question": queries[0]["question"].upper()})
        components = {t["id"]: e641.digest(("invented-root", t["id"])) for t in tables}
        with fixture_database(tables) as db:
            summary = census(tables, queries, db, components, reserved_components=())
            self.assertEqual(summary["status"], "source-capacity-pass")
            self.assertEqual(summary["registered_source_floor"], 48)
            self.assertEqual(summary["verified_primary_complete_components"], 48)
            self.assertEqual(summary["admitted_current_source_counts"]["question_rows"], 97)
            self.assertEqual(summary["e641_ordering_baseline"]["selected_pair_output_arity"], {"1/1": 48})
            reserved = {components[tables[0]["id"]], "history-only-component"}
            reduced = census(tables, queries, db, components, reserved_components=reserved)
            self.assertEqual(reduced["registered_source_floor"], 48)
            self.assertEqual(reduced["status"], "source-capacity-miss")
            self.assertEqual(reduced["verified_primary_complete_components"], 47)
            self.assertEqual(reduced["admitted_current_source_counts"]["components_reserved"], 1)
            self.assertEqual(reduced["admitted_current_source_counts"]["components_eligible"], 47)
        body = json.dumps(reduced, sort_keys=True)
        for identifier in [tables[0]["id"], *components.values(), "payloadfixture", "article fixture",
                           "What output matches", "history-only-component"]:
            self.assertNotIn(identifier, body)
        self.assertFalse(reduced["candidate_or_role_issued"])
        self.assertFalse(reduced["model_executed"])

    def test_priority_precedes_singleton_and_propagates_whole_component_flags(self):
        tables, queries = put([table("foo", title="same invented ancestor"),
                               table("stronger", title="same invented ancestor", strong=True),
                               table("reserved_leaf"), table("unresolved_leaf"),
                               table("numeric", numeric=True), table("word_echo", answer_echo=True)])
        roots = {"foo": "ancestor", "stronger": "ancestor", "reserved_leaf": "reserved",
                 "unresolved_leaf": "unresolved", "numeric": "numeric", "word_echo": "echo"}
        with fixture_database(tables) as db:
            result = census(tables, queries, db, roots, reserved_components={"reserved"},
                            unresolved_components={"unresolved", "reserved"})
            reordered = census(list(reversed(tables)), list(reversed(queries)), db, roots,
                               reserved_components={"reserved"}, unresolved_components={"unresolved", "reserved"})
        self.assertEqual(result, reordered)
        self.assertEqual(result["admitted_current_source_counts"]["components_with_both_reservation_and_unresolved_flags"], 1)
        self.assertEqual(result["e641_ordering_baseline"]["counts"]["eligible_combinatorial_pairs"], 4)
        self.assertEqual(result["e641_ordering_baseline"]["counts"]["selected_strong"], 1)
        self.assertEqual(result["e641_ordering_baseline"]["selected_pair_output_arity"], {"1/1": 2, "2/2": 1})
        self.assertEqual(result["first_stop_counts"]["not_distinct_singleton_rows"], 1)
        self.assertEqual(result["first_stop_counts"]["answer_echo"], 1)
        self.assertEqual(result["verified_primary_complete_components"], 1)
        self.assertEqual(result["stricter_sensitivities_among_primary_passes"]["both_shell_and_whole_table_uniqueness"], 1)

    def test_sqlite_parity_and_structured_conflicting_aliases(self):
        tables, queries = put([table("passed"), table("mismatched"), table("bad_alias"), table("unqueried")])
        queries = [q for q in queries if q["table_id"] != "unqueried"]
        raw_alias = deepcopy(queries[-1])
        raw_alias["sql"]["conds"][0][-1] = "different"
        queries.append(raw_alias)
        roots = {t["id"]: t["id"] + ".root" for t in tables}
        changed_database = deepcopy(tables)
        changed_database[1]["rows"][0][-1] = "mismatched_sql_coordinate"
        with fixture_database(changed_database) as db:
            result = census(tables, queries, db, roots, reserved_components=())
            self.assertEqual(result["verified_primary_complete_components"], 1)
            self.assertEqual(result["admitted_current_source_counts"]["eligible_components_with_questions"], 3)
            counts = result["e641_ordering_baseline"]["counts"]
            stops = result["e641_ordering_baseline"]["endpoint_stop_reasons"]
            self.assertEqual(counts["sqlite_table_unqualified"], 1)
            self.assertEqual(stops["table-db-row-coordinate-parity-or-duplicate"], 1)
            self.assertEqual(stops["conflicting-normalized-question"], 1)
            with self.assertRaisesRegex(e641.SourceStop, "component-map"):
                census(tables, queries, db, {"passed": "omitted tables"}, reserved_components=())
            db.execute("PRAGMA query_only=OFF")
            with self.assertRaisesRegex(e641.SourceStop, "read-only-sqlite"):
                census(tables, queries, db, roots, reserved_components=())

    def test_unmodified_e641_dev_census_parity_on_same_invented_role(self):
        tables, queries = put([table("first", title="shared component"),
                               table("second", title="shared component", strong=True),
                               table("standalone", numeric=True), table("echoing", answer_echo=True),
                               table("no_queries")])
        queries = [q for q in queries if q["table_id"] != "no_queries"]
        index = {t["id"]: "shared" if t["id"] in ("first", "second") else t["id"] for t in tables}
        db = fixture_database(tables)
        try:
            def raw_lines(path, _max_bytes):
                return iter({"dev.tables.jsonl": tables, "dev.jsonl": queries}[path.name])
            with patch.object(e641, "json_lines", side_effect=raw_lines):
                with patch.object(e641.sqlite3, "connect", return_value=db):
                    original = e641.census(Path("/invented"), {"row_max_bytes": 5000,
                                           "development_questions": len(queries), "strict_min": 0, "strong_min": 0})
            current = census(tables, queries, db, index, reserved_components=())
            result = current["e641_ordering_baseline"]
            self.assertEqual(result["selected_pair_output_arity"], original["selected_pair_output_arity"])
            self.assertEqual(result["endpoint_stop_reasons"], original["endpoint_stop_reasons"])
            for key, count in result["counts"].items():
                if key != "physical_pairs_considered":
                    self.assertEqual(count, original["counts"].get(key, 0), key)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
