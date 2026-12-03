"""Run only on synthetic table and archive fixtures."""
import copy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sqlite3
import tarfile
import tempfile

import qualify_e641 as q


def line_bytes(records):
    return b"".join(q.canonical(row) + b"\n" for row in records)


def table(table_id, title, rows):
    return {"id": table_id, "page_id": title + "-id", "page_title": title,
            "header": ["Region", "Result", "Code"], "types": ["text", "real", "text"], "rows": rows}


def question(table_id, name, *, agg=0, select=1, filters=None):
    return {"table_id": table_id, "question": name,
            "sql": {"agg": agg, "sel": select, "conds": filters if filters is not None else []}}


def emit_db(destination, records):
    with sqlite3.connect(destination) as sql:
        for row in records:
            physical = q.safe_table_name(row["id"])
            sql.execute(f'CREATE TABLE "{physical}" (col0 text, col1 real, col2 text)')
            sql.executemany(f'INSERT INTO "{physical}" VALUES (?, ?, ?)',
                            [(a.lower(), int(b.replace(",", "")), c.lower()) for a, b, c in row["rows"]])


def archive_members(path, members, extra=None):
    with tarfile.open(path, "w:bz2", format=tarfile.USTAR_FORMAT) as archive:
        folder = tarfile.TarInfo("data")
        folder.type = tarfile.DIRTYPE
        archive.addfile(folder)
        for name, body in members.items():
            item = tarfile.TarInfo(name)
            item.size = len(body)
            archive.addfile(item, BytesIO(body))
        if extra:
            archive.addfile(extra, BytesIO(bytes(extra.size)))


def for_fixture(archive, questions=11):
    lock = q.parse_json(q.LOCK_PATH.read_bytes())
    payload = archive.read_bytes()
    lock.update(archive_bytes=len(payload), archive_sha256=sha256(payload).hexdigest(),
                development_questions=questions, strict_min=2, strong_min=1)
    return lock


def expect_stop(archive, lock, expected):
    try:
        q.run(archive, lock)
    except q.SourceStop as error:
        assert str(error) == expected, repr(error)
    else:
        raise AssertionError("expected source stop")


def fixture():
    with tempfile.TemporaryDirectory(prefix="kam-e641-generated-") as scratch:
        root = Path(scratch)
        rows = [["North", "11", "k"], ["North", "12", "m"],
                ["South", "21", "k"], ["South", "22", "m"], ["Other", "98", "z"]]
        second = [["East", "40", "a"], ["West", "50", "b"], ["Mid", "60", "z"],
                  ["Mid", "70", "c"], ["Mid", "80", "d"]]
        tables = [table("a-1", "Generated alpha", rows),
                  table("a-2", "Generated duplicate on another page", list(reversed(rows))),
                  table("b-1", "Generated beta", second)]
        qa = [question("a-1", "Which northern result?", filters=[[0, 0, "North"]]),
              question("a-1", "Which southern result?", filters=[[0, 0, "South"]]),
              question("a-1", "Which northern result?", filters=[[0, 0, "North"]]),
              question("a-2", "Which result for North?", filters=[[0, 0, "North"]]),
              question("a-2", "Which result for South?", filters=[[0, 0, "South"]]),
              question("b-1", "Which eastern result?", filters=[[0, 0, "East"]]),
              question("b-1", "Which western result?", filters=[[0, 0, "West"]]),
              question("b-1", "A repeated ambiguous question", filters=[[0, 0, "West"]]),
              question("b-1", "A repeated ambiguous question", filters=[[0, 0, "East"]]),
              question("b-1", "How few?", agg=3),
              question("b-1", "Find two simultaneously", filters=[[0, 0, "East"], [2, 0, "a"]])]
        db = root / "generated.db"
        emit_db(db, tables)
        primary = q.Table.parse(tables[0])
        numeric_where = q.supported_program((0, 0, ((1, 1, "20"),)), primary)
        with sqlite3.connect(db) as sql:
            geometry = q.reconcile(sql, primary)
            assert q.execute(sql, primary, geometry, numeric_where) == frozenset({2, 3, 4})
        member = {"data/dev.jsonl": line_bytes(qa), "data/dev.tables.jsonl": line_bytes(tables),
                  "data/dev.db": db.read_bytes(),
                  "data/train.jsonl": b"\xff\0excluded-train-is-not-JSON",
                  "data/test.db": b"excluded-test-is-not-SQLite"}
        archive = root / "generated.tar.bz2"
        archive_members(archive, member)
        lock = for_fixture(archive)
        result = q.run(archive, lock)
        assert result["passed"] and result["counts"]["selected_strict"] == 2
        assert result["counts"]["selected_strong"] == 1 and result["counts"]["selected_one_literal_shape"] == 2
        assert result["counts"]["eligible_combinatorial_pairs"] == 3
        assert result["counts"]["conservative_development_components"] == 2
        assert result["endpoint_stop_reasons"] == {
            "aggregation": 1, "conflicting-normalized-question": 1, "redundant-filter": 1,
        }
        assert result["transport"]["excluded_members_traversed"] == 2
        assert result["transport"]["excluded_members_decoded_as_records"] == 0
        assert result["selected_pair_output_arity"] == {"1/1": 1, "2/2": 1}
        assert q.run(archive, {**lock, "strict_min": 3})["passed"] is False
        expect_stop(archive, {**lock, "archive_sha256": "0" * 64}, "archive-checksum")
        expect_stop(archive, {**lock, "expanded_max_bytes": 1}, "expanded-archive-budget")
        expect_stop(archive, {**lock, "member_max_bytes": 12}, "bad-member-type-or-size")
        expect_stop(archive, {**lock, "member_header_max": 2}, "tar-header-budget")
        expect_stop(archive, {**lock, "development_questions": 12}, "exact-development-question-count")

        bad = root / "bad.tar.bz2"
        archive_members(bad, {**member, "./data/dev.jsonl": member["data/dev.jsonl"]})
        expect_stop(bad, for_fixture(bad), "duplicate-canonical-tar-member")
        archive_members(bad, {**member, "data/unknown.jsonl": b"{}"})
        expect_stop(bad, for_fixture(bad), "unapproved-tar-member")
        no_db = {name: payload for name, payload in member.items() if name != "data/dev.db"}
        archive_members(bad, no_db)
        expect_stop(bad, for_fixture(bad), "missing-literal-dev-member")
        symlink = tarfile.TarInfo("data/dev.db")
        symlink.type = tarfile.SYMTYPE
        symlink.linkname = "data/test.db"
        archive_members(bad, no_db, symlink)
        expect_stop(bad, for_fixture(bad), "bad-member-type-or-size")

        corrupt = copy.deepcopy(tables)
        corrupt[-1]["rows"][0][1] = "1234"
        archive_members(bad, {**member, "data/dev.tables.jsonl": line_bytes(corrupt)})
        parity_stop = q.run(bad, for_fixture(bad))
        assert parity_stop["counts"]["sqlite_table_unqualified"] == 1 and not parity_stop["passed"]

        duplicate_value = q.Table.parse(table("generated", "Pair",
            [["a", "1,000", "x"], ["b", "+1000.00", "y"], ["c", "2", "z"]]))
        p = q.Program(1, ((0, 0, "a"),))
        b = q.Program(1, ((0, 0, "b"),))
        assert q.paired(duplicate_value, q.Endpoint("aa", p, frozenset([0])),
                        q.Endpoint("bb", b, frozenset([1]))) is None
        assert q.direct_matches((("no", 1), ("yes", 2)), ((1, 1, 1),)) == frozenset([1])
        output = root / "aggregate.safe.json"
        q.write_exclusive(output, {"generated": True})
        try:
            q.write_exclusive(output, {"overwrite": True})
        except FileExistsError:
            pass
        else:
            raise AssertionError("receipt overwritten")
        return {"generated_only": True, "independent_expected_strict": 2,
                "independent_expected_strong": 1, "observed_components": 2,
                "permuted_bank_duplicate_grouped": True, "duplicate_numeric_answer_stopped": True,
                "excluded_member_invalid_body_left_unparsed": True,
                "typed_decimal_inequality_and_sqlite_exact": True,
                "owner_archive_membership_and_bounds_checks": 9,
                "sqlite_disagreement_and_unchanged_receipt_checked": True, "passed": True}


if __name__ == "__main__":
    print(q.canonical(fixture()).decode())
