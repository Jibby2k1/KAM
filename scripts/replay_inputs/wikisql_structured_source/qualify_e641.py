"""Bounded owner-local WikiSQL development census. This module has no network path."""
import argparse
import bz2
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import tarfile
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parent
LOCK_PATH = ROOT / "SOURCE_LOCK.json"
BLOCK = 512
CHUNK = 1024 * 1024
DECIMAL = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?\Z")
SQL_IDENTIFIER = re.compile(r"[A-Za-z0-9_]{1,160}\Z")
OPS = ("=", ">", "<")


class SourceStop(Exception):
    """Typed stage-wide failure."""


class Unqualified(Exception):
    """An ineligible record within an otherwise valid source."""


def require(ok, reason, error=SourceStop):
    if not ok:
        raise error(reason)


def unique_object(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate-json-key")
        result[key] = value
    return result


def parse_json(payload):
    return json.loads(payload, parse_float=Decimal, object_pairs_hook=unique_object,
                      parse_constant=lambda _: require(False, "non-finite-json"))


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      sort_keys=True, allow_nan=False).encode("utf-8")


def digest(value):
    return sha256(canonical(value)).hexdigest()


def verified_member_stream(archive, destination, lock):
    """Write only the frozen development members after a complete archive digest check."""
    approved = set(lock["development_members"])
    excluded = set(lock["excluded_member_names"])
    seen, member_seals = set(), {}
    member_headers, expanded = 0, 0
    fd = os.open(archive, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        properties = os.fstat(stream.fileno())
        require(stat.S_ISREG(properties.st_mode), "archive-not-regular")
        require(properties.st_size == lock["archive_bytes"] <= lock["compressed_max_bytes"],
                "archive-length")
        compressed = stream.read(lock["archive_bytes"] + 1)
        require(len(compressed) == lock["archive_bytes"], "archive-length")
        require(sha256(compressed).hexdigest() == lock["archive_sha256"], "archive-checksum")
        with bz2.BZ2File(io.BytesIO(compressed), "rb") as decoded:
            def take(count, *, eof_ok=False):
                nonlocal expanded
                payload = decoded.read(count)
                expanded += len(payload)
                require(expanded <= lock["expanded_max_bytes"], "expanded-archive-budget")
                require(eof_ok or len(payload) == count, "archive-truncated")
                return payload

            while True:
                header = take(BLOCK)
                if header == bytes(BLOCK):
                    require(take(BLOCK) == bytes(BLOCK), "tar-double-end-marker")
                    while tail := take(CHUNK, eof_ok=True):
                        require(not any(tail), "tar-nonzero-trailer")
                    break
                member_headers += 1
                require(member_headers <= lock["member_header_max"], "tar-header-budget")
                item = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
                name = item.name.removeprefix("./")
                if item.isdir():
                    name = name.removesuffix("/")
                require(name not in seen, "duplicate-canonical-tar-member")
                seen.add(name)
                require(name == "data" or name in approved or name in excluded,
                        "unapproved-tar-member")
                if name == "data":
                    require(item.isdir() and item.size == 0, "bad-data-directory")
                    continue
                require(item.type in {tarfile.REGTYPE, tarfile.AREGTYPE} and
                        0 < item.size <= lock["member_max_bytes"], "bad-member-type-or-size")
                left = item.size
                if name in approved:
                    output = destination / Path(name).name
                    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    member_hash = sha256()
                    with os.fdopen(fd, "wb") as target:
                        while left:
                            payload = take(min(CHUNK, left))
                            member_hash.update(payload)
                            target.write(payload)
                            left -= len(payload)
                    member_seals[name] = {"bytes": item.size, "sha256": member_hash.hexdigest()}
                else:
                    while left:
                        left -= len(take(min(CHUNK, left)))
                pad = (-item.size) % BLOCK
                require(not any(take(pad)), "tar-nonzero-padding")
    require(set(member_seals) == approved, "missing-literal-dev-member")
    return {
        "tar_headers": member_headers, "expanded_bytes": expanded,
        "dev_member_seals": member_seals, "excluded_members_traversed": len(seen & excluded),
        "excluded_members_decoded_as_records": 0, "excluded_members_written": 0,
    }


def json_lines(path, limit):
    with path.open("rb") as stream:
        while line := stream.readline(limit + 1):
            require(len(line) <= limit and line.strip(), "json-row-length")
            row = parse_json(line)
            require(type(row) is dict, "non-object-native-row")
            yield row


def text_key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def printable(value):
    if type(value) is str:
        return value
    require(type(value) in {int, Decimal}, "unsupported-cell-type", Unqualified)
    return str(value)


def numeric(value):
    text = printable(value).strip()
    require(len(text) <= 80 and DECIMAL.fullmatch(text), "noncanonical-numeric-text", Unqualified)
    result = Decimal(text.replace(",", ""))
    require(result.is_finite(), "nonfinite-decimal", Unqualified)
    return result


def comparable(value, kind, *, database=False):
    if kind == "real":
        if database and type(value) is float:
            require(math.isfinite(value), "nonfinite-sqlite-number", Unqualified)
            return Decimal(repr(value))
        return numeric(value)
    require(type(value) is str, "nontext-text-cell", Unqualified)
    return value.lower()


def collision_value(value):
    try:
        # Positive zeros, signs, and grouped thousands compare by exact numeric value.
        return ("real", numeric(value))
    except Unqualified:
        return ("text", text_key(printable(value)))


@dataclass(frozen=True)
class Table:
    table_id: str
    page_id: str
    page_title: str
    header: tuple
    types: tuple
    rows: tuple

    @classmethod
    def parse(cls, item):
        table_id = item.get("id")
        header, kinds, rows = item.get("header"), item.get("types"), item.get("rows")
        require(type(table_id) is str and bool(table_id)
                and type(header) is list and 1 <= len(header) <= 128
                and all(type(v) is str for v in header)
                and type(kinds) is list and len(header) == len(kinds)
                and all(k in ("text", "real") for k in kinds)
                and type(rows) is list and 1 <= len(rows) <= 5000
                and all(type(row) is list and len(row) == len(header) for row in rows),
                "invalid-released-table-shape")
        require(all(type(value) in (str, int, Decimal) or value is None
                    for row in rows for value in row), "invalid-released-cell-type")
        page_id, page_title = item.get("page_id", ""), item.get("page_title", "")
        require(type(page_id) in (str, int) and type(page_title) is str, "invalid-page-metadata")
        return cls(table_id, str(page_id), page_title, tuple(header), tuple(kinds), tuple(map(tuple, rows)))

    def aliases(self):
        headers = tuple(map(text_key, self.header))
        rows = tuple(tuple(text_key(printable(v)) if v is not None else None for v in row)
                     for row in self.rows)
        keys = [
            ("ordered-bank", digest((headers, rows))),
            ("row-permuted-bank", digest((headers, sorted(rows, key=canonical)))),
        ]
        if self.page_id.strip() and self.page_id.strip() != "0":
            keys.append(("page-id", self.page_id.strip()))
        if title := text_key(self.page_title.replace("_", " ")):
            keys.append(("page-title", title))
        return keys


class Components:
    def __init__(self, table_ids):
        self.parents = {table: table for table in table_ids}
        self.keys = {}

    def root(self, table):
        parent = self.parents[table]
        while parent != self.parents[parent]:
            old = parent
            parent = self.parents[parent]
            self.parents[old] = self.parents[parent]
        self.parents[table] = parent
        return parent

    def connect(self, key, table):
        leader = self.root(self.keys.setdefault(key, table))
        current = self.root(table)
        if current != leader:
            self.parents[max(current, leader)] = min(current, leader)


@dataclass(frozen=True)
class Program:
    column: int
    predicates: tuple


def structured(raw, table):
    require(type(raw) is dict and {"agg", "sel", "conds"} <= raw.keys(),
            "invalid-author-program-shape")
    require(type(raw["agg"]) is int and 0 <= raw["agg"] <= 5 and
            type(raw["sel"]) is int and 0 <= raw["sel"] < len(table.header)
            and type(raw["conds"]) is list, "invalid-author-program-code")
    terms = []
    for part in raw["conds"]:
        require(type(part) is list and len(part) == 3, "invalid-author-condition-schema")
        col, op, value = part
        require(type(col) is int and 0 <= col < len(table.header) and type(op) is int
                and 0 <= op < 4 and type(value) in (str, int, Decimal), "invalid-author-condition-code")
        terms.append((col, op, printable(value)))
    return raw["agg"], raw["sel"], tuple(sorted(terms))


def supported_program(key, table):
    agg, selected, terms = key
    require(agg == 0, "aggregation", Unqualified)
    require(terms, "empty-filter", Unqualified)
    pred_cols = [col for col, _, _ in terms]
    require(selected not in pred_cols and len(pred_cols) == len(set(pred_cols)),
            "non-distinct-condition-columns", Unqualified)
    require(len({text_key(header) for header in table.header}) == len(table.header)
            and all(text_key(header) for header in table.header), "ambiguous-header", Unqualified)
    predicates = []
    for col, op, value in terms:
        kind = table.types[col]
        require(op < len(OPS) and (kind == "real" or op == 0),
                "out-of-scope-comparator", Unqualified)
        require(0 < len(value) <= 200 and value.strip(), "empty-or-unbounded-literal", Unqualified)
        predicates.append((col, op, comparable(value, kind)))
    return Program(selected, tuple(predicates))


def safe_table_name(table_id):
    name = table_id if table_id.startswith("table") else "table_" + table_id.replace("-", "_")
    require(SQL_IDENTIFIER.fullmatch(name), "invalid-sqlite-table-identifier", Unqualified)
    return name


def reconcile(connection, table):
    physical = safe_table_name(table.table_id)
    declared = connection.execute(f'PRAGMA table_info("{physical}")').fetchall()
    widths = tuple((f"col{i}", kind) for i, kind in enumerate(table.types))
    require(tuple((row[1], row[2].lower()) for row in declared) == widths, "db-schema", Unqualified)
    sql = f'SELECT rowid, * FROM "{physical}" ORDER BY rowid'
    observed = connection.execute(sql).fetchmany(len(table.rows) + 1)
    require(len(observed) == len(table.rows), "db-row-count", Unqualified)
    database_rows = tuple(tuple(comparable(v, k, database=True) for v, k in zip(row[1:], table.types))
                          for row in observed)
    direct_rows = tuple(tuple(comparable(v, k) for v, k in zip(row, table.types)) for row in table.rows)
    require(database_rows == direct_rows and len(set(direct_rows)) == len(direct_rows),
            "db-row-coordinate-parity-or-duplicate", Unqualified)
    row_ordinal = {entry[0]: i for i, entry in enumerate(observed)}
    return physical, row_ordinal, direct_rows


def test_predicate(row, predicate):
    col, op, value = predicate
    if op == 0:
        return row[col] == value
    if op == 1:
        return row[col] > value
    return row[col] < value


def direct_matches(rows, predicates):
    return frozenset(i for i, row in enumerate(rows) if all(test_predicate(row, p) for p in predicates))


def execute(connection, table, geometry, program):
    physical, row_ordinal, rows = geometry
    where = " AND ".join(f'"col{c}" {OPS[op]} ?' for c, op, _ in program.predicates)
    arguments = [float(v) if type(v) is Decimal else v for _, _, v in program.predicates]
    require(all(type(v) is not float or math.isfinite(v) for v in arguments),
            "unsupported-sqlite-bind", Unqualified)
    sql = f'SELECT rowid, "col{program.column}" FROM "{physical}" WHERE {where} ORDER BY rowid'
    observed = connection.execute(sql, arguments).fetchall()
    sqlite_answer = tuple((row_ordinal[r], comparable(v, table.types[program.column], database=True))
                          for r, v in observed)
    expected = direct_matches(rows, program.predicates)
    require(expected and sqlite_answer ==
            tuple((i, rows[i][program.column]) for i in sorted(expected)), "sql-projection-parity", Unqualified)
    require(all(direct_matches(rows, program.predicates[:i] + program.predicates[i + 1:]) != expected
                for i in range(len(program.predicates))), "redundant-filter", Unqualified)
    return expected


@dataclass(frozen=True)
class Endpoint:
    question: str
    program: Program
    result_rows: frozenset


def paired(table, a, b):
    if a.program.column != b.program.column:
        return None
    only_a = a.result_rows - b.result_rows
    only_b = b.result_rows - a.result_rows
    retained = a.result_rows | b.result_rows
    if not only_a or not only_b or len(retained) == len(table.rows):
        return None
    column = a.program.column
    values = [collision_value(row[column]) for row in table.rows]
    va, vb = {values[i] for i in only_a}, {values[i] for i in only_b}
    if va & vb:
        return None
    false_or_rival_a = {value for i, value in enumerate(values) if i not in a.result_rows or i in b.result_rows}
    false_or_rival_b = {value for i, value in enumerate(values) if i not in b.result_rows or i in a.result_rows}
    tightened_collision = not (va & false_or_rival_a or vb & false_or_rival_b)
    pa, pb = a.program.predicates, b.program.predicates
    one_literal = (tuple(p[:2] for p in pa) == tuple(p[:2] for p in pb) and
                   sum(p[-1] != q[-1] for p, q in zip(pa, pb)) == 1)
    return {
        "strong": min(len(va), len(vb)) >= 2, "one_literal_shape": one_literal,
        "unique_exclusive_values_outside_target": tightened_collision,
        "shared_result_cells": len(a.result_rows & b.result_rows),
        "distinct_exclusive_values": tuple(sorted((len(va), len(vb)))),
        "result_cells": tuple(sorted((len(a.result_rows), len(b.result_rows)))),
        "matched_filter_cells": len(a.result_rows) * len(pa) + len(b.result_rows) * len(pb),
        "background_selected_column_cells": len(table.rows) - len(retained),
        "full_bank_cells": len(table.rows) * len(table.header),
        "pair_complete_at_5_possible": max(len(a.result_rows), len(b.result_rows)) <= 5,
    }


def census(directory, lock):
    tables, questions = {}, defaultdict(lambda: defaultdict(set))
    for raw in json_lines(directory / "dev.tables.jsonl", lock["row_max_bytes"]):
        table = Table.parse(raw)
        require(table.table_id not in tables, "duplicate-release-table-id")
        tables[table.table_id] = table
    require(tables, "empty-table-member")
    components = Components(tables)
    for table in tables.values():
        for key in table.aliases():
            components.connect(key, table.table_id)
    total = 0
    for item in json_lines(directory / "dev.jsonl", lock["row_max_bytes"]):
        table_id, question = item.get("table_id"), item.get("question")
        require(type(table_id) is str and table_id in tables and type(question) is str and
                bool(question := text_key(question)), "malformed-question-or-table-join")
        total += 1
        questions[table_id][question].add(structured(item.get("sql"), tables[table_id]))
        components.connect(("repeated-question", question), table_id)
    require(total == lock["development_questions"], "exact-development-question-count")
    rejects, counts, best, names = Counter(), Counter(), {}, set()
    name_counts = Counter(
        name for table_id in tables
        if SQL_IDENTIFIER.fullmatch(name := table_id if table_id.startswith("table")
                                  else "table_" + table_id.replace("-", "_"))
    )
    uri = (directory / "dev.db").as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA trusted_schema=OFF")
        for table_id, question_groups in sorted(questions.items()):
            table = tables[table_id]
            comp = components.root(table_id)
            endpoints = []
            physical = None
            for question, aliases in sorted(question_groups.items()):
                if len(aliases) != 1:
                    rejects["conflicting-normalized-question"] += 1
                    continue
                try:
                    program = supported_program(next(iter(aliases)), table)
                    if physical is None:
                        name = safe_table_name(table_id)
                        require(name_counts[name] == 1 and name not in names,
                                "duplicate-author-sqlite-name")
                        names.add(name)
                        try:
                            physical = reconcile(conn, table)
                            counts["sqlite_complete_table_parity"] += 1
                        except Unqualified as failure:
                            counts["sqlite_table_unqualified"] += 1
                            rejects["table-" + str(failure)] += 1
                            break
                        except sqlite3.Error:
                            counts["sqlite_table_unqualified"] += 1
                            rejects["table-sqlite-read"] += 1
                            break
                    endpoint = Endpoint(question, program, execute(conn, table, physical, program))
                    endpoints.append(endpoint)
                    counts["verified_endpoints"] += 1
                except Unqualified as failure:
                    rejects[str(failure)] += 1
            for a, b in combinations(endpoints, 2):
                if candidate := paired(table, a, b):
                    counts["eligible_combinatorial_pairs"] += 1
                    counts["eligible_combinatorial_strong"] += int(candidate["strong"])
                    priority = (not candidate["strong"], digest(("kam-e641-pair-v1", table_id,
                                                                  a.question, b.question)))
                    if comp not in best or priority < best[comp][0]:
                        best[comp] = priority, candidate
    counts["tables_with_development_questions"] = len(questions)
    counts["development_question_rows"] = total
    counts["unique_normalized_question_table_joins"] = sum(map(len, questions.values()))
    counts["tables_with_exact_page_id_or_title"] = sum(
        any(space in {"page-id", "page-title"} for space, _ in table.aliases()) for table in tables.values())
    counts["released_development_tables"] = len(tables)
    counts["conservative_development_components"] = len({components.root(k) for k in tables})
    counts["question_present_components"] = len({components.root(k) for k in questions})
    counts["selected_strict"] = len(best)
    arity = Counter()
    for _, candidate in best.values():
        for field in ("strong", "one_literal_shape", "unique_exclusive_values_outside_target",
                      "pair_complete_at_5_possible"):
            counts["selected_" + field] += int(candidate[field])
        for field in ("shared_result_cells", "matched_filter_cells", "background_selected_column_cells",
                      "full_bank_cells"):
            counts["selected_" + field] += candidate[field]
        arity["/".join(map(str, candidate["result_cells"]))] += 1
    counts.setdefault("selected_strong", 0)
    passed = counts["selected_strict"] >= lock["strict_min"] and counts["selected_strong"] >= lock["strong_min"]
    return {"passed": passed, "counts": dict(counts), "endpoint_stop_reasons": dict(rejects),
            "selected_pair_output_arity": dict(arity)}


def run(archive, lock):
    with tempfile.TemporaryDirectory(prefix="kam-e641-dev-") as scratch:
        directory = Path(scratch)
        byte_seal = verified_member_stream(archive, directory, lock)
        aggregate = census(directory, lock)
    return {"transport": byte_seal, **aggregate}


def write_exclusive(path, record):
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
        try:
            temp.write(canonical(record) + b"\n")
            temp.flush()
            os.fsync(temp.fileno())
            os.link(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def verify_stage(pin):
    manifest = (ROOT / "E641_SOURCE.sha256").read_bytes()
    require(re.fullmatch(r"[a-f0-9]{64}", pin) and sha256(manifest).hexdigest() == pin,
            "stage-checksum")
    expected = {"PROTOCOL.md", "README.md", "SOURCE_LOCK.json",
                "fixture_e641.py", "qualify_e641.py", "generated.safe.json"}
    checked = set()
    for line in manifest.decode("ascii").splitlines():
        file_hash, name = line.split()
        require(name in expected - checked and sha256((ROOT / name).read_bytes()).hexdigest() == file_hash,
                "stage-member-checksum")
        checked.add(name)
    require(checked == expected, "stage-member-inventory")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock_bytes = LOCK_PATH.read_bytes()
    lock = parse_json(lock_bytes)
    protocol_sha = sha256((ROOT / "PROTOCOL.md").read_bytes()).hexdigest()
    stage_sha = sha256((ROOT / "E641_SOURCE.sha256").read_bytes()).hexdigest()
    source_sha = sha256(Path(__file__).read_bytes()).hexdigest()
    receipt = {"study": lock["study"], "scope": lock["scope"], "source_lock_sha256": sha256(lock_bytes).hexdigest(),
               "protocol_sha256": protocol_sha, "stage_sha256": stage_sha, "source_sha256": source_sha,
               "archive_sha256": lock["archive_sha256"], "archive_bytes": lock["archive_bytes"],
               "producer_revision": lock["publisher_revision"], "model_executed": False,
               "prior_history_joined": False, "publisher_train_test_parsed": False,
               "official_test_opened": False, "held_evaluation_authorized": False}
    try:
        verify_stage(args.stage_sha256)
        result = run(args.archive, lock)
    except SourceStop as failure:
        receipt.update(status="source-stop", reason=str(failure))
    except (OSError, ValueError, tarfile.TarError, sqlite3.Error, EOFError, UnicodeError, ArithmeticError):
        receipt.update(status="source-stop", reason="bounded-decode-or-runtime")
    else:
        receipt.update(status="source-capacity-pass" if result["passed"] else "source-capacity-miss", **result)
    write_exclusive(args.output, receipt)
    return 0 if receipt["status"] == "source-capacity-pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
