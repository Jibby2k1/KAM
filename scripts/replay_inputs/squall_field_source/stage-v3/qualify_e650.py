"""E650 automatic, owner-local source census. Standard library only."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha1, sha256
from io import StringIO
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import stat
from urllib.parse import parse_qs, unquote, urlsplit
import unicodedata
from zipfile import BadZipFile, ZipFile


STUDY = "kam-e650-squall-source-v1"
SCOPE = "squall-dev-0"
STAGE_FILES = {"PROSPECTIVE_E650.md", "SOURCE_LOCK_E650.json", "qualify_e650.py", "fixture_e650.py", "README.md"}
HEX = re.compile(r"[0-9a-f]{64}\Z")
OID = re.compile(r"[0-9a-f]{40}\Z")
TABLE_ID = re.compile(r"([0-9]{1,8})_([0-9]{1,8})\Z")
QUESTION_ID = re.compile(rb"nt-[0-9]{1,10}\Z")
CONTEXT = re.compile(r"csv/([0-9]{1,8})-csv/([0-9]{1,8})\.csv\Z")
COL = re.compile(r"c([1-9][0-9]*)\Z", re.ASCII)
NUM = re.compile(r"[+-]?(?:[0-9]{1,40}(?:\.[0-9]{1,30})?|\.[0-9]{1,30})\Z", re.ASCII)
STRING = re.compile(rb'"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"')
STRUCTURE = re.compile(rb'["\[\]{}]')
SCALAR = re.compile(rb'(?:true|false|null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[Ee][+-]?[0-9]+)?)')
WS = re.compile(rb'[ \n\t\r]*')
WORD = re.compile(r"[^\W_]+", re.UNICODE)
PTB = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]", "-LCB-": "{", "-RCB-": "}"}
REVIEW_FLOORS = {"families": 48, "nonliteral_column_families": 12}
MAX_WTQ_EXPANDED = 768 << 20
MAX_MEMBER = 2 << 20


class Stop(Exception):
    """Fixed, public-safe failure code only."""


class Exclusion(Exception):
    """Known source row outside the prospective mechanically admitted subset."""


def demand(condition, code, failure=Stop):
    if not condition:
        raise failure(code)


def canonical_json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False) + "\n").encode()


def digest(value):
    return sha256(value).hexdigest()


def file_digest(path):
    result = sha256()
    with path.open("rb") as source:
        for part in iter(lambda: source.read(1 << 20), b""):
            result.update(part)
    return result.hexdigest()


def blob(raw):
    return sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def reject_constant(_):
    raise Stop("non-json-constant")


def unique_fields(pairs):
    result = dict(pairs)
    demand(len(result) == len(pairs), "duplicate-json-field")
    return result


def parse_json(raw):
    try:
        return json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=unique_fields,
                          parse_constant=reject_constant, parse_float=Decimal)
    except (json.JSONDecodeError, UnicodeError, RecursionError):
        raise Stop("invalid-json") from None


def read_private(path, cap):
    st = path.lstat()
    demand(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid() and
           st.st_mode & 0o077 == 0 and 0 < st.st_size <= cap, "owner-artifact-mode-or-bound")
    return path.read_bytes()


def check_capture_root(directory):
    check = directory.lstat()
    demand(stat.S_ISDIR(check.st_mode) and check.st_uid == os.getuid() and check.st_mode & 0o077 == 0,
           "owner-input-directory-mode")


def authenticate_stage(pin):
    directory = Path(__file__).resolve().parent
    manifest = directory / "E650_STAGE.sha256"
    demand(HEX.fullmatch(pin) and file_digest(manifest) == pin, "stage-manifest-pin")
    entries = {}
    for line in manifest.read_text().splitlines():
        pair = line.split("  ")
        demand(len(pair) == 2, "stage-manifest-format")
        checksum, name = pair
        demand(name not in entries and name in STAGE_FILES and HEX.fullmatch(checksum),
               "stage-manifest-roster")
        entries[name] = checksum
    demand(set(entries) == STAGE_FILES and all(file_digest(directory / f) == h for f,h in entries.items()),
           "stage-source-pin")
    return parse_json((directory / "SOURCE_LOCK_E650.json").read_bytes())


def authenticate_capture(directory, manifest_pin, lock):
    check_capture_root(directory)
    raw = read_private(directory / "source-manifest.json", 32 << 10)
    demand(HEX.fullmatch(manifest_pin) and digest(raw) == manifest_pin, "capture-manifest-pin")
    manifest = parse_json(raw)
    demand(type(manifest) is dict and set(manifest) == {"study", "scope", "objects"} and
           manifest["study"] == STUDY and manifest["scope"] == SCOPE, "capture-manifest-scope")
    objects = manifest["objects"]
    demand(type(objects) is dict and set(objects) == set(lock["objects"]), "capture-object-roster")
    opened = {}
    for name, pin in lock["objects"].items():
        ref = objects[name]
        demand(type(ref) is dict and set(ref) == {"url", "bytes", "sha256"} and ref["url"] == pin["url"]
               and type(ref["bytes"]) is int and 0 < ref["bytes"] <= pin["max_bytes"]
               and type(ref["sha256"]) is str and HEX.fullmatch(ref["sha256"]), "capture-object-contract")
        if pin["exact_bytes"] is not None:
            demand(ref["bytes"] == pin["exact_bytes"], "capture-exact-size")
        path = directory / name
        if name.endswith(".zip"):
            st = path.lstat()
            demand(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid() and st.st_mode & 0o077 == 0 and
                   st.st_size == ref["bytes"] and file_digest(path) == ref["sha256"], "archive-capture-pin")
            opened[name] = path
        else:
            content = read_private(path, pin["max_bytes"])
            demand(len(content) == ref["bytes"] and digest(content) == ref["sha256"], "object-capture-pin")
            demand(pin["git_blob"] is not None and blob(content) == pin["git_blob"], "publisher-blob-pin")
            opened[name] = content
    return opened, manifest


def string_end(raw, i):
    match = STRING.match(raw, i)
    demand(match is not None, "squall-record-string")
    return match.end()


def skip_value(raw, i):
    if raw[i:i+1] == b'"':
        return string_end(raw, i)
    initial = raw[i:i+1]
    if initial not in (b"[", b"{"):
        match = SCALAR.match(raw, i)
        demand(match is not None, "squall-record-scalar")
        return match.end()
    stack = [b"]" if initial == b"[" else b"}"]
    i += 1
    while stack:
        demand(len(stack) <= 64, "squall-record-depth")
        match = STRUCTURE.search(raw, i)
        demand(match is not None, "squall-record-boundary")
        symbol = match.group()
        i = match.end()
        if symbol == b'"':
            i = string_end(raw, i - 1)
        elif symbol in (b"[", b"{"):
            stack.append(b"]" if symbol == b"[" else b"}")
        else:
            demand(stack.pop() == symbol, "squall-record-boundary")
    return i


def skip_white(raw, i):
    return WS.match(raw, i).end()


def outer_records(raw):
    start = skip_white(raw, 0)
    demand(raw[start:start+1] == b"[", "squall-top-array")
    i = skip_white(raw, start+1)
    demand(raw[i:i+1] != b"]", "squall-empty")
    while True:
        start = i
        demand(raw[i:i+1] == b"{", "squall-top-row")
        fields = {}
        i = skip_white(raw, i+1)
        while True:
            k = string_end(raw, i)
            key = parse_json(raw[i:k])
            demand(key not in fields, "duplicate-squall-row-key")
            i = skip_white(raw, k)
            demand(raw[i:i+1] == b":", "squall-row-key-value")
            left = skip_white(raw, i+1)
            right = skip_value(raw, left)
            fields[key] = (left, right)
            i = skip_white(raw, right)
            marker = raw[i:i+1]
            demand(marker in (b",", b"}"), "squall-row-delimiter")
            if marker == b"}":
                break
            i = skip_white(raw, i+1)
        demand("tbl" in fields, "squall-table-key")
        left, right = fields["tbl"]
        table = parse_json(raw[left:right])
        demand(type(table) is str and TABLE_ID.fullmatch(table), "squall-table-id-shape")
        yield table, start, i+1
        i = skip_white(raw, i+1)
        if raw[i:i+1] == b"]":
            demand(skip_white(raw, i+1) == len(raw), "squall-array-tail")
            break
        demand(raw[i:i+1] == b",", "squall-array-delimiter")
        i = skip_white(raw, i+1)


def scoped_squall(raw, roster_raw, expected_rows):
    roster = parse_json(roster_raw)
    demand(type(roster) is list and 0 < len(roster) <= 4096 and
           all(type(table) is str and TABLE_ID.fullmatch(table) for table in roster) and
           len(set(roster)) == len(roster), "dev0-roster-schema")
    tables = set(roster)
    rows, seen_tables = {}, set()
    count = 0
    for tbl, start, stop in outer_records(raw):
        count += 1
        if tbl not in tables:
            continue
        row = parse_json(raw[start:stop])
        qid = row.get("nt")
        demand(type(qid) is str and qid.isascii() and QUESTION_ID.fullmatch(qid.encode()) and
               qid not in rows and row["tbl"] == tbl, "duplicate-or-invalid-scoped-question")
        rows[qid] = row
        seen_tables.add(tbl)
    demand(count == expected_rows and 0 < len(seen_tables) <= len(tables), "squall-source-cardinality")
    return rows, count, tables - seen_tables, tables


class WTQArchive:
    def __init__(self, path, lock):
        self.archive = ZipFile(path)
        self.prefix = lock["wtq_zip_prefix"]
        self.decompressed = []
        entries = self.archive.infolist()
        demand(len(entries) <= 40_000 and sum(item.file_size for item in entries) <= MAX_WTQ_EXPANDED,
               "wtq-central-directory-bounds")
        self.files = {}
        for item in entries:
            name = item.filename
            parsed = PurePosixPath(name)
            kind = stat.S_IFMT(item.external_attr >> 16)
            demand(name.startswith(self.prefix) and parsed.as_posix() == name.rstrip("/") and
                   not any(part in (".", "..") for part in parsed.parts) and "\\" not in name and
                   name not in self.files and not item.flag_bits & 1 and
                   kind in (0, stat.S_IFDIR if item.is_dir() else stat.S_IFREG),
                   "wtq-archive-member-shape")
            self.files[name] = item

    def close(self):
        self.archive.close()

    def member(self, relative, cap=MAX_MEMBER):
        name = self.prefix + relative
        item = self.files.get(name)
        demand(item is not None and not item.is_dir() and 0 < item.file_size <= cap, "wtq-required-member")
        with self.archive.open(item) as src:
            content = src.read(cap + 1)
        demand(len(content) == item.file_size, "wtq-member-size")
        self.decompressed.append(relative)
        return content


def unescape_tsv(value):
    escapes = {"n": "\n", "p": "|", "\\": "\\"}
    # Single-pass decoding preserves a literal backslash before n or p.
    tokens = re.split(r"(\\.)", value)
    demand(all(not token.startswith("\\") or (len(token) == 2 and token[1] in escapes)
               for token in tokens) and all("\\" not in part for part in tokens[::2]), "wtq-tsv-escape")
    return "".join(escapes[token[1]] if token.startswith("\\") else token for token in tokens)


@dataclass(frozen=True)
class Question:
    utterance: str
    context: str
    answers: tuple[str, ...]


def wtq_questions(archive, squall, lock):
    pin = lock["wtq_training_member"]
    raw = archive.member(pin["path"], pin["exact_bytes"])
    demand(blob(raw) == pin["git_blob"] and len(raw) == pin["exact_bytes"], "wtq-training-blob-pin")
    header, *lines = raw.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    demand(header.rstrip(b"\r") == b"id\tutterance\tcontext\ttargetValue" and
           len(lines) == lock["wtq_training_all_rows"], "wtq-training-cardinality")
    wanted = {qid.encode(): qid for qid in squall}
    found = {}
    all_ids = set()
    for line in lines:
        ident = line.split(b"\t", 1)[0]
        demand(QUESTION_ID.fullmatch(ident) and ident not in all_ids, "wtq-training-id-shape")
        all_ids.add(ident)
        if ident not in wanted:
            continue
        fields = line.rstrip(b"\r").decode("utf-8", "strict").split("\t")
        demand(len(fields) == 4, "wtq-scoped-row-width")
        _, question, csv_path, target = fields
        context = CONTEXT.fullmatch(csv_path)
        qid = wanted[ident]
        demand(context is not None and "_".join(context.groups()) == squall[qid]["tbl"],
               "wtq-squall-table-provenance")
        utterance = unescape_tsv(question)
        demand(bool(words(utterance)), "wtq-empty-utterance")
        found[qid] = Question(utterance, csv_path, tuple(unescape_tsv(x) for x in target.split("|")))
    demand(set(found) == set(squall), "wtq-dev-join-incomplete")
    return found


def words(value):
    return tuple(WORD.findall(unicodedata.normalize("NFKC", value).casefold()))


def text_key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def article_scope(raw):
    metadata = parse_json(raw)
    demand(type(metadata) is dict and type(metadata.get("url")) is str and type(metadata.get("title")) is str and
           type(metadata.get("tableIndex")) is int and metadata["tableIndex"] >= 0, "wtq-page-metadata")
    url = urlsplit(metadata["url"])
    demand(url.scheme in ("http", "https") and url.netloc.casefold() == "en.wikipedia.org" and
           not url.fragment and not re.search(r"%(?![0-9a-fA-F]{2})", url.path), "wtq-page-url")
    try:
        query = parse_qs(url.query, keep_blank_values=True, strict_parsing=True, errors="strict") if url.query else {}
    except (ValueError, UnicodeError):
        raise Stop("wtq-page-url-query") from None
    printed = text_key(re.sub(r"\s*[-–]\s*Wikipedia\s*$", "", metadata["title"], flags=re.I))
    demand(bool(printed), "wtq-page-title")
    if url.path == "/wiki":
        # The author captured rendered article HTML with both the stable page ID
        # and a revision ID. A later revision of the same page still joins.
        demand(metadata["url"].startswith("http://en.wikipedia.org/wiki?") and "#" not in metadata["url"]
               and set(query) == {"action", "curid", "oldid"} and query["action"] == ["render"]
               and all(len(query[key]) == 1 and re.fullmatch(r"[1-9][0-9]*", query[key][0])
                       for key in ("curid", "oldid")), "wtq-page-render-url-query")
        return (("enwiki-page-id", query["curid"][0]), ("title", printed))
    if url.path.startswith("/wiki/"):
        title = unquote(url.path[len("/wiki/"):], errors="strict")
        demand(not (set(query) - {"oldid"}), "wtq-page-url-query")
    else:
        demand(url.path == "/w/index.php" and set(query) <= {"oldid", "title"} and
               len(query.get("title", [])) == 1, "wtq-page-url-path")
        title = query["title"][0]
    if "oldid" in query:
        demand(len(query["oldid"]) == 1 and re.fullmatch(r"[1-9][0-9]*", query["oldid"][0]),
               "wtq-page-revision-shape")
    title_key = text_key(title.replace("_", " "))
    demand(bool(title_key), "wtq-page-title")
    return tuple(("title", value) for value in sorted({title_key, printed}))


@dataclass(frozen=True)
class Table:
    headers: tuple[str, ...]
    values: tuple[tuple[str, ...], ...]
    page_keys: tuple[tuple[str, str], ...]
    ordered_key: str
    unordered_key: str


def physical_table(archive, csv_path):
    context = CONTEXT.fullmatch(csv_path)
    corpus, number = context.groups()
    page_path = f"page/{corpus}-page/{number}.json"
    page_keys = article_scope(archive.member(page_path))
    raw = archive.member(csv_path).decode("utf-8", "strict")
    # Publisher v1.0.2 CSV quotes fields and backslash-escapes inner quotes.
    # We disable doublequote because the publisher writer uses backslash.
    try:
        parsed = tuple(tuple(row) for row in csv.reader(StringIO(raw, newline=""), strict=True,
                                                        escapechar="\\", doublequote=False))
    except csv.Error:
        raise Stop("wtq-physical-csv") from None
    demand(len(parsed) >= 2 and 1 <= len(parsed[0]) <= 1024 and
           all(len(row) == len(parsed[0]) for row in parsed) and
           all("\x00" not in value for row in parsed for value in row), "wtq-physical-table-shape")
    headers, *rows = parsed
    names = tuple(map(text_key, headers))
    normalized = tuple(tuple(map(text_key, row)) for row in rows)
    ordered = digest(canonical_json([names, normalized]))
    unordered = digest(canonical_json([names, sorted(normalized)]))
    return Table(headers, tuple(rows), page_keys, ordered, unordered)


class Components:
    def __init__(self, identities):
        self.parent = {key:key for key in identities}

    def find(self, key):
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def source_components(questions, tables):
    parts = Components(tables)
    key_owner = {}
    for table_id, table in tables.items():
        keys = [("page", value) for value in table.page_keys]
        keys += [("ordered", table.ordered_key), ("row-permuted", table.unordered_key)]
        for key in keys:
            parts.union(table_id, key_owner.setdefault(key, table_id))
    for question in questions.values():
        key = ("utterance", words(question.utterance))
        parts.union(question.context, key_owner.setdefault(key, question.context))
    return {key:parts.find(key) for key in tables}


@dataclass(frozen=True)
class Lookup:
    column: int
    literal: str
    numeric: bool
    nonliteral: bool


def paired_span(group, upper):
    return (type(group) is list and all(type(x) is int and 0 <= x < upper for x in group)
            and len(set(group)) == len(group))


def scalar_shape(value):
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value, re.ASCII):
        return "iso-date"
    if NUM.fullmatch(value):
        return "decimal"
    return "text"


def exact_type_key(value, numeric):
    scalar = str(value) if type(value) in (int, Decimal) else value
    demand(type(scalar) is str and scalar != "", "invalid-scalar", Exclusion)
    if not numeric:
        return unicodedata.normalize("NFC", scalar)
    demand(NUM.fullmatch(scalar), "non-plain-decimal", Exclusion)
    # Decimal.normalize() follows the active Decimal context. Remove zeros
    # in fixed-point text instead so every registered digit stays exact.
    value = format(Decimal(scalar), "f")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return "0" if value in ("-0", "0") else value


def exact_answer_key(value):
    scalar = str(value) if type(value) in (int, Decimal) else value
    demand(type(scalar) is str and bool(scalar.strip()), "invalid-answer-value", Exclusion)
    numeric = NUM.fullmatch(scalar) is not None
    return numeric, exact_type_key(scalar, numeric)


def annotation(row, question, table):
    necessary = {"nt", "tbl", "columns", "nl", "tgt", "sql", "align"}
    demand(type(row) is dict and necessary <= set(row), "scoped-annotation-fields", Exclusion)
    nl_tokens = row["nl"]
    demand(type(nl_tokens) is list and 0 < len(nl_tokens) <= 1024 and
           all(type(token) is str and bool(token) for token in nl_tokens), "author-tokenization", Exclusion)
    normalized_author = words(" ".join(PTB.get(token, token) for token in nl_tokens))
    demand(normalized_author == words(question.utterance), "native-author-question-token-agreement", Exclusion)
    columns = row["columns"]
    demand(type(columns) is list and len(columns) == len(table.headers) and
           all(type(column) is list and len(column) in (4, 5) and type(column[0]) is str and
               type(column[1]) is list and all(type(token) is str for token in column[1]) and
               type(column[2]) is list and all(type(suffix) is str for suffix in column[2]) and
               type(column[3]) is str and bool(column[3])
               for column in columns), "publisher-ordered-columns", Exclusion)
    demand(tuple(text_key(column[0]) for column in columns) == tuple(map(text_key, table.headers)),
           "publisher-original-header-agreement", Exclusion)

    sql = row["sql"]
    demand(type(sql) is list and len(sql) == 8 and
           all(type(token) is list and len(token) == 3 and type(token[0]) is str and
               type(token[2]) is list and all(type(x) is int and 0 <= x < len(nl_tokens) for x in token[2])
               for token in sql), "unsupported-sql-token-shape", Exclusion)
    for index, expected in ((0, "select"), (2, "from"), (3, "w"), (4, "where"), (6, "=")):
        typ, val, _ = sql[index]
        demand(typ == "Keyword" and type(val) is str and val.casefold() == expected,
               "unsupported-single-lookup-grammar", Exclusion)
    projected = sql[1][1]
    selector = sql[5][1]
    demand(sql[1][0] == sql[5][0] == "Column" and type(projected) is str and type(selector) is str,
           "unsupported-project-or-filter-role", Exclusion)
    selected_column = COL.fullmatch(projected)
    demand(selected_column is not None and 2 <= int(selected_column[1]) <= len(table.headers),
           "unsupported-project-or-filter-role", Exclusion)
    col = int(selected_column[1])-1
    literal_type, literal_value, literal_span = sql[7]
    numeric = literal_type == "Literal.Number"
    demand((numeric and selector in ("c1", "c1_number")) or (literal_type == "Literal.String" and selector == "c1"),
           "unsupported-project-or-filter-role", Exclusion)
    demand(len(literal_span) in (1, 2) and literal_span == sorted(literal_span), "literal-span-shape", Exclusion)
    expected_span = set(range(literal_span[0], literal_span[-1] + 1))
    demand(type(literal_value) in (str, int, Decimal), "literal-value-shape", Exclusion)
    literal = str(literal_value)
    if not numeric and len(literal) >= 2 and literal[0] == literal[-1] == "'":
        unquoted = literal[1:-1]
        # SQL string literal escapes are doubled single quotes.
        demand("'" not in unquoted.replace("''", ""), "literal-quote-grammar", Exclusion)
        literal = unquoted.replace("''", "'")
    literal = exact_type_key(literal, numeric)

    align = row["align"]
    demand(type(align) is list and all(type(item) is list and len(item) == 2 and
           paired_span(item[0], len(nl_tokens)) and paired_span(item[1], len(sql)) for item in align),
           "manual-alignment-shape", Exclusion)
    projection, associated_literal = set(), set()
    for question_indices, sql_indices in align:
        if 1 in sql_indices:
            demand(5 not in sql_indices and 7 not in sql_indices, "mixed-field-alignment", Exclusion)
            projection.update(question_indices)
        if 7 in sql_indices:
            associated_literal.update(question_indices)
    demand(bool(projection) and expected_span <= associated_literal and
           not projection & associated_literal, "empty-or-overlapping-field-alignment", Exclusion)
    q_terms = set(words(" ".join(PTB.get(nl_tokens[i], nl_tokens[i]) for i in sorted(projection))))
    header_terms = set(words(table.headers[col]))
    demand(bool(q_terms) and bool(header_terms), "empty-select-phrase", Exclusion)
    return Lookup(col, literal, numeric, not bool(q_terms & header_terms)), tuple(c[3] for c in columns)


def lookup_coordinate(spec, table):
    canonical_labels = tuple(exact_type_key(first[0], spec.numeric) for first in table.values)
    matches = [(physical, values[spec.column]) for physical, values in enumerate(table.values)
               if canonical_labels[physical] == spec.literal]
    demand(len(matches) == 1, "non-singleton-filter", Exclusion)

    # The second resolver sees no selected row and returns physical row and
    # payload independently through a parameterized SQL query.
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("CREATE TABLE lookup (physical INTEGER PRIMARY KEY, anchor TEXT COLLATE BINARY, value TEXT)")
        connection.executemany("INSERT INTO lookup VALUES (?, ?, ?)",
                               ((i, first, table.values[i][spec.column]) for i, first in enumerate(canonical_labels)))
        observed = connection.execute("SELECT physical, value FROM lookup WHERE anchor=?", (spec.literal,)).fetchall()
    finally:
        connection.close()
    demand(observed == matches, "independent-coordinate-replay")
    return matches[0]


@dataclass(frozen=True)
class Plan:
    target: tuple[int, int]
    row_donor: int
    column_donor: int
    row_sham: tuple[int, int]
    column_sham: tuple[int, int]
    nonliteral: bool


def source_plan(spec, column_types, row, question, table):
    rows, cols = len(table.values), len(table.headers)
    demand(3 <= rows <= 64 and 4 <= cols <= 25 and rows * (cols-1) <= 1024,
           "table-geometry", Exclusion)
    labels = tuple(text_key(first[0]) for first in table.values)
    headers = tuple(map(text_key, table.headers))
    demand(all(labels) and all(headers) and len(set(labels)) == len(labels) and len(set(headers)) == len(headers),
           "ambiguous-or-empty-physical-addresses", Exclusion)
    r, cell = lookup_coordinate(spec, table)
    c = spec.column
    target = row["tgt"]
    if type(target) is list:
        demand(len(target) == 1, "squall-non-singleton-answer", Exclusion)
        target = target[0]
    demand(len(question.answers) == 1 and
           exact_answer_key(cell) == exact_answer_key(target) == exact_answer_key(question.answers[0]),
           "publisher-singleton-answer-agreement", Exclusion)

    eligible_rows = [i for i, values in enumerate(table.values)
                     if i != r and scalar_shape(values[0]) == scalar_shape(table.values[r][0])]
    compatible_columns = [j for j in range(1, cols) if j != c and column_types[j] == column_types[c]]
    demand(len(eligible_rows) >= 2 and len(compatible_columns) >= 2, "matched-sham-capacity", Exclusion)
    row_value_type = scalar_shape(cell)
    sham_columns = tuple(j for j in compatible_columns if
                         table.values[r][j].strip() and scalar_shape(table.values[r][j]) == row_value_type)
    demand(len(sham_columns) >= 2, "matched-sham-value-class", Exclusion)
    for donor_r in eligible_rows:
        for donor_c in sham_columns:
            values = tuple(table.values[i][j] for i, j in ((r, c), (donor_r, c), (r, donor_c), (donor_r, donor_c)))
            if any(not value.strip() or scalar_shape(value) != row_value_type for value in values):
                continue
            if len({exact_answer_key(value) for value in values}) != 4:
                continue
            selected = Plan((r, c), donor_r, donor_c, tuple(eligible_rows[:2]), sham_columns[:2], spec.nonliteral)
            validate_maps(table, selected)
            return selected
    raise Exclusion("distinct-compatible-four-corners")


def swap_fields(fields, indexes):
    if indexes is None:
        return fields
    a, b = indexes
    demand(a != b and 0 <= a < len(fields) and 0 <= b < len(fields), "map-transposition-geometry")
    new = list(fields)
    new[a], new[b] = new[b], new[a]
    return tuple(new)


def validate_maps(table, plan):
    r, c = plan.target
    rows = tuple(values[0] for values in table.values)
    columns = table.headers
    active_row, active_col = (r, plan.row_donor), (c, plan.column_donor)
    cases = (
        (None, None, (r, c)),
        (active_row, None, (plan.row_donor, c)),
        (None, active_col, (r, plan.column_donor)),
        (active_row, active_col, (plan.row_donor, plan.column_donor)),
        (plan.row_sham, None, (r,c)),
        (None, plan.column_sham, (r,c)),
        (plan.row_sham, plan.column_sham, (r,c)),
    )
    demand(len({case[2] for case in cases[:4]}) == 4 and
           all(change is None or 0 not in change for _, change, _ in cases),
           "map-exact-target-geometry")
    for row_change, col_change, expected in cases:
        new_rows = swap_fields(rows, row_change)
        new_cols = swap_fields(columns, col_change)
        independently_resolved = tuple((i, j) for i, label in enumerate(new_rows)
                                       for j, header in enumerate(new_cols[1:], 1)
                                       if label == rows[r] and header == columns[c])
        demand(independently_resolved == (expected,) and Counter(new_rows) == Counter(rows) and
               Counter(new_cols) == Counter(columns) and new_cols[0] == columns[0],
               "map-exact-coordinate-or-multiset")


def question_rank(qid, plan):
    return (not plan.nonliteral, sha256(f"kam-e650-dev0-selection-v1|{qid}".encode()).hexdigest())


def census(opened, lock):
    squall, source_size, unannotated, rostered = scoped_squall(opened["squall.json"], opened["dev-0.ids"], lock["squall_all_rows"])
    archive = WTQArchive(opened["wtq-v1.0.2.zip"], lock)
    try:
        questions = wtq_questions(archive, squall, lock)
        # Retain rostered tables with no annotations in the provenance graph:
        # they can join otherwise distinct source components by table or page identity.
        contexts = {f"csv/{root}-csv/{number}.csv"
                    for table in rostered for root, number in [TABLE_ID.fullmatch(table).groups()]}
        demand({question.context for question in questions.values()} <= contexts,
               "author-roster-covers-scoped-original-context")
        tables = {context: physical_table(archive, context) for context in sorted(contexts)}
        observed_members = tuple(archive.decompressed)
    finally:
        archive.close()
    components = source_components(questions, tables)
    excluded = Counter()
    eligible = {}
    bins = defaultdict(list)
    for qid, row in squall.items():
        question = questions[qid]
        table = tables[question.context]
        try:
            spec, column_types = annotation(row, question, table)
            plan = source_plan(spec, column_types, row, question, table)
        except Exclusion as exc:
            excluded[str(exc)] += 1
            continue
        eligible[qid] = plan
        bins[components[question.context]].append(qid)
    selected = [min(group, key=lambda qid: question_rank(qid, eligible[qid])) for group in bins.values()]
    admitted = sum(eligible[qid].nonliteral for qid in selected)
    demand(len(squall) == len(eligible) + sum(excluded.values()), "complete-scoped-question-denominator")
    allowed_members = {lock["wtq_training_member"]["path"], *tables}
    for path in tables:
        corpus, number = CONTEXT.fullmatch(path).groups()
        allowed_members.add(f"page/{corpus}-page/{number}.json")
    demand(len(observed_members) == len(allowed_members) and set(observed_members) == allowed_members,
           "exact-dev-member-open-roster")
    return {
        "squall_total_row_envelopes": source_size,
        "squall_non_dev0_rows_fields_uninterpreted": source_size - len(squall),
        "member_opens": {"original_training_tsv": 1, "dev0_table_csv": len(tables),
                         "dev0_page_metadata": len(tables), "other": 0},
        "dev0_questions": len(squall), "dev0_tables": len(tables),
        "dev0_tables_without_squall_annotations": len(unannotated),
        "dev0_source_components_before_eligibility": len(set(components.values())),
        "mechanically_eligible_questions": len(eligible),
        "structural_exclusion_counts": dict(sorted(excluded.items())),
        "mechanically_eligible_components": len(selected),
        "nonliteral_column_components": admitted,
        "registered_floors": REVIEW_FLOORS,
        "optimistic_structure_floor_passed": len(selected) >= REVIEW_FLOORS["families"] and
                                          admitted >= REVIEW_FLOORS["nonliteral_column_families"],
        "human_review_complete": False, "source_history_clearance_complete": False,
        "scorer_or_remote_run_authorized": False, "raw_rows_emitted": False,
        "graph_scope": "complete-dev0-exact-article-table-question-before-eligibility",
    }


def write_safe(output, report):
    output.mkdir(mode=0o700)
    wire = canonical_json(report)
    path = output / "census.safe.json"
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(wire)
    return digest(wire)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    caught = (OSError, UnicodeError, BadZipFile, ValueError, OverflowError, sqlite3.Error)
    try:
        lock = authenticate_stage(args.stage_sha256)
        opened, manifest = authenticate_capture(args.input, args.manifest_sha256, lock)
    except Stop as exc:
        print("E650 stopped " + str(exc))
        return 2
    except caught:
        print("E650 stopped unsupported-capture-representation-or-io")
        return 2
    base = dict(study=STUDY, scope=SCOPE, stage_sha256=args.stage_sha256,
                capture_manifest_sha256=args.manifest_sha256, capture_objects=manifest["objects"])
    try:
        statement = census(opened, lock)
    except Stop as exc:
        reason = str(exc)
    except caught:
        reason = "unsupported-source-representation-or-io"
    else:
        print(write_safe(args.output, dict(base, status="development-source-census", **statement)))
        return 0
    result = dict(base, status="development-source-stop", reason=reason, raw_rows_emitted=False,
                  scorer_or_remote_run_authorized=False)
    print(write_safe(args.output, result))
    print("E650 stopped " + reason)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
