"""Owner-local exact development corpus ingress and count-only geometry gate."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import re
import stat


STUDY = "kam-e658-imtqa-role-source-v1"
ROLE = "official-development"
MANIFEST = "source-manifest.json"
STAGE_MANIFEST = "E658_STAGE.sha256"
QUESTIONS = "dev_questions.json"
TABLES = "dev_tables.json"
STAGE_FILES = {
    "PROSPECTIVE_E658.md",
    "SOURCE_FORMAT_E658_V2.md",
    "SOURCE_LOCK_E658.json",
    "qualify_e658.py",
    "fixture_e658.py",
    "fixture.safe.json",
    "README.md",
}
ROLES = ("row_attribute", "row_index", "column_attribute", "column_index")
TABLE_FIELDS = {
    "table_id", "table_type", "file_name", "cell_ID_matrix",
    "chinese_cell_value_list", "english_cell_value_list", *ROLES,
}
QUESTION_FIELDS = {
    "table_id", "question_id", "file_name", "chinese_question",
    "english_question", "answer_cell_list", "question_type",
}
QUESTION_TYPES = ("single_cell", "one_row", "one_col", "arbitrary_cells")
HEX256 = re.compile(r"[0-9a-f]{64}")
MANIFEST_MAX_BYTES = 8192


class ScopeStop(Exception):
    """Only fixed, aggregate-safe reason names enter this exception."""


def require(truth, reason):
    if not truth:
        raise ScopeStop(reason)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def git_blob_sha1(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()


def distinct_dict(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate-json-key")
        result[key] = value
    return result


def reject_constant(_):
    raise ScopeStop("nonfinite-json-constant")


def decode(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=distinct_dict,
                          parse_constant=reject_constant)
    except (ValueError, RecursionError):
        raise ScopeStop("invalid-utf8-json") from None


def canonical_json(payload):
    return (json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("ascii")


def hash_pin(value):
    return isinstance(value, str) and HEX256.fullmatch(value) is not None


def checked_bytes(path, cap, *, private=False):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        with os.fdopen(os.open(path, flags), "rb") as stream:
            before = os.fstat(stream.fileno())
            require(stat.S_ISREG(before.st_mode), "input-not-regular-file")
            if private:
                require(stat.S_IMODE(before.st_mode) == 0o600
                        and before.st_uid == os.getuid(), "owner-input-file-custody")
            require(before.st_size <= cap, "input-byte-cap")
            raw = stream.read(cap + 1)
            after = os.fstat(stream.fileno())
            require(len(raw) == before.st_size == after.st_size
                    and before.st_mtime_ns == after.st_mtime_ns,
                    "input-changed-during-read")
    except OSError:
        raise ScopeStop("input-file-unavailable") from None
    return raw


def verify_stage(stage, pin):
    require(hash_pin(pin), "stage-pin-format")
    raw = checked_bytes(stage / STAGE_MANIFEST, MANIFEST_MAX_BYTES)
    require(sha256(raw) == pin, "stage-manifest-pin")
    members = {}
    try:
        for line in raw.decode("ascii").splitlines():
            digest, name = line.split("  ")
            require(name in STAGE_FILES and name not in members and hash_pin(digest),
                    "stage-member-set")
            members[name] = digest
    except ValueError:
        raise ScopeStop("stage-manifest-format") from None
    require(members.keys() == STAGE_FILES, "stage-member-set")
    for name, digest in members.items():
        require(sha256(checked_bytes(stage / name, 262144)) == digest, "stage-member-digest")
    return decode(checked_bytes(stage / "SOURCE_LOCK_E658.json", MANIFEST_MAX_BYTES))


def verified_capture(directory, pin, lock):
    require(hash_pin(pin), "capture-pin-format")
    try:
        info = directory.lstat()
    except OSError:
        raise ScopeStop("owner-input-directory-unavailable") from None
    require(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700
            and info.st_uid == os.getuid(), "owner-input-directory-custody")
    raw = checked_bytes(directory / MANIFEST, MANIFEST_MAX_BYTES, private=True)
    require(sha256(raw) == pin, "capture-manifest-pin")
    manifest = decode(raw)
    require(type(manifest) is dict and manifest.keys() == {
        "study", "scope", "publisher_commit", "c_uda_computational_use_confirmed", "objects",
    }, "capture-manifest-fields")
    require(manifest["study"] == STUDY and manifest["scope"] == ROLE
            and manifest["publisher_commit"] == lock["publisher_commit"]
            and manifest["c_uda_computational_use_confirmed"] is True, "capture-study-role-license")
    objects = manifest["objects"]
    require(type(objects) is dict and objects.keys() == {QUESTIONS, TABLES}, "capture-object-set")
    for name, observed in objects.items():
        expected = lock["objects"][name]
        require(type(observed) is dict and observed.keys() == {*expected, "sha256"}
                and hash_pin(observed["sha256"])
                and type(observed["bytes"]) is int
                and all(observed[key] == val for key, val in expected.items()),
                "capture-object-publisher-identity")

    bodies = {}
    for name, observed in objects.items():
        body = checked_bytes(directory / name, observed["bytes"], private=True)
        require(len(body) == observed["bytes"] and sha256(body) == observed["sha256"]
                and git_blob_sha1(body) == observed["git_blob_sha1"], "capture-object-byte-identity")
        bodies[name] = body
    return bodies, {name: obj["sha256"] for name, obj in objects.items()}


def present_string(value):
    if type(value) is not str or not value.strip() or "\0" in value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def author_records(payload, identity, fields, expected_count):
    require(type(payload) in (list, dict) and len(payload) == expected_count,
            "published-roster-count")
    out = {}
    entries = enumerate(payload) if type(payload) is list else payload.items()
    extra_fields = 0
    for outer, row in entries:
        require(type(row) is dict and fields <= row.keys(), "publisher-record-schema")
        inner = row[identity]
        require(present_string(inner) and inner not in out, "publisher-record-identity")
        require(type(payload) is list or outer == inner, "publisher-container-identity")
        out[inner] = row
        extra_fields += bool(row.keys() - fields)
    return out, extra_fields


def span_contains(a, b):
    return a[0] <= b[0] and a[1] >= b[1]


def span_overlaps(a, b):
    return max(a[0], b[0]) <= min(a[1], b[1])


def span_gap(a, b):
    return max(a[0] - b[1], b[0] - a[1]) - 1


@dataclass(frozen=True)
class Cell:
    row: tuple[int, int]
    col: tuple[int, int]
    role: str
    nonblank: bool


@dataclass(frozen=True)
class Table:
    identity: str
    kind: str
    filename: str
    original_grid: tuple
    cells: dict
    dense_group: tuple
    sparse_group: tuple
    within_role_repeats: int


def valid_value(value):
    return value is None or type(value) in (str, int, bool) or (
        type(value) is float and isfinite(value)
    )


def nonblank(value):
    if type(value) is str:
        return present_string(value)
    return type(value) in (int, float, bool)


def parse_table(row, kinds):
    require(type(row["table_type"]) is str and row["table_type"] in kinds
            and present_string(row["file_name"]), "publisher-table-provenance")
    matrix = row["cell_ID_matrix"]
    values = row["chinese_cell_value_list"]
    require(type(matrix) is list and matrix and type(matrix[0]) is list
            and matrix[0], "publisher-grid-shape")
    width = len(matrix[0])
    require(type(values) is list and values and all(valid_value(v) for v in values),
            "publisher-chinese-cell-values")

    occurrences = defaultdict(list)
    for ridx, line in enumerate(matrix):
        require(type(line) is list and len(line) == width, "publisher-grid-shape")
        for cidx, cell_id in enumerate(line):
            require(type(cell_id) is int and 0 <= cell_id < len(values),
                    "publisher-grid-cell-id")
            occurrences[cell_id].append((ridx, cidx))
    require(len(occurrences) == len(values), "publisher-grid-value-coverage")

    explicit_roles = {}
    indexed_roles = {}
    within_role_repeats = 0
    for role in ROLES:
        ids = row[role]
        require(type(ids) is list, "publisher-role-schema")
        indexed_roles[role] = set()
        for cell_id in ids:
            require(type(cell_id) is int, "publisher-role-cell-id-type")
            require(cell_id in occurrences, "publisher-role-cell-id-outside-bank")
            prior = explicit_roles.get(cell_id)
            require(prior is None or prior == role, "publisher-role-cell-id-cross-role")
            if prior == role:
                within_role_repeats += 1
            explicit_roles[cell_id] = role
            indexed_roles[role].add(cell_id)

    cells = {}
    for cell_id, coords in occurrences.items():
        r0 = min(r for r, _ in coords)
        r1 = max(r for r, _ in coords)
        c0 = min(c for _, c in coords)
        c1 = max(c for _, c in coords)
        require(len(coords) == (r1 - r0 + 1) * (c1 - c0 + 1),
                "publisher-merged-cell-nonrectangular")
        cells[cell_id] = Cell((r0, r1), (c0, c1), explicit_roles.get(cell_id, "pure_data"),
                              nonblank(values[cell_id]))

    dense = tuple(tuple(cells[idx].role for idx in line) for line in matrix)
    sparse_coords = []
    for role in ROLES:
        positions = tuple(sorted(pos for idx in indexed_roles[role] for pos in occurrences[idx]))
        sparse_coords.append(positions)
    sparse = (len(matrix), width, *sparse_coords)
    return Table(row["table_id"], row["table_type"], row["file_name"],
                 tuple(map(tuple, matrix)), cells, dense, sparse, within_role_repeats)


def target_geometry(table, target):
    row_rivals = []
    col_rivals = []
    row_headers = []
    col_headers = []
    for idx, candidate in table.cells.items():
        if not candidate.nonblank or candidate is target:
            continue
        same_row = span_overlaps(candidate.row, target.row)
        same_col = span_overlaps(candidate.col, target.col)
        if candidate.role == "pure_data":
            if same_row and not same_col:
                row_rivals.append(idx)
            if same_col and not same_row:
                col_rivals.append(idx)
        if candidate.role in ROLES[:2] and not same_col and span_contains(candidate.row, target.row):
            row_headers.append((span_gap(candidate.col, target.col), idx))
        if candidate.role in ROLES[2:] and not same_row and span_contains(candidate.col, target.col):
            col_headers.append((span_gap(candidate.row, target.row), idx))
    return row_rivals, col_rivals, row_headers, col_headers


def unique_nearest(headers):
    if not headers:
        return None, "absent"
    best = min(gap for gap, _ in headers)
    nearest = [cell_id for gap, cell_id in headers if gap == best]
    if len(nearest) != 1:
        return None, "tie"
    return nearest[0], "unique"


def exact_join(questions, tables):
    groups = defaultdict(list)
    for index, row in enumerate(questions.values()):
        table_id = row["table_id"]
        require(type(table_id) is str and table_id in tables and row["file_name"] == tables[table_id].filename,
                "publisher-question-table-join")
        question = row["chinese_question"]
        kind = row["question_type"]
        answers = row["answer_cell_list"]
        require(present_string(question) and type(kind) is str and kind in QUESTION_TYPES,
                "publisher-question-shape")
        require(type(answers) is list and all(type(x) is int for x in answers),
                "publisher-answer-id-schema")
        groups[(table_id, question)].append((index, kind, tuple(answers)))
    return groups


def question_census(questions, tables):
    groups = exact_join(questions, tables)
    result = Counter()
    attrition_by_kind = {kind: Counter() for kind in sorted({t.kind for t in tables.values()})}
    by_question_type = Counter()
    table_counts = Counter()
    axes = {axis: Counter() for axis in (
        "row_only_rivals", "column_only_rivals", "row_attachment", "column_attachment",
        "row_attachment_role", "column_attachment_role",
    )}
    widths = []
    lane_widths = {axis: [] for axis in ("row_only_rivals", "column_only_rivals")}

    def assign(disposition, table, n=1):
        result[disposition] += n
        attrition_by_kind[table.kind][disposition] += n

    for (table_id, _), copies in groups.items():
        table = tables[table_id]
        by_question_type.update(kind for _, kind, _ in copies)
        interpretations = {(kind, frozenset(answers)) for _, kind, answers in copies}
        if len(interpretations) != 1:
            assign("duplicate_wording_conflicting_labels", table, len(copies))
            continue
        if len(copies) > 1:
            assign("duplicate_wording_same_labels", table, len(copies) - 1)
        _, kind, answers = copies[0]

        if kind != "single_cell" or len(answers) != 1:
            assign("not_single_author_answer_cell", table)
            continue
        target = table.cells.get(answers[0])
        if target is None:
            assign("author_answer_id_outside_bank", table)
            continue
        if target.role != "pure_data" or not target.nonblank:
            assign("answer_not_nonblank_pure_data", table)
            continue

        row, col, row_headers, col_headers = target_geometry(table, target)
        row_id, row_status = unique_nearest(row_headers)
        col_id, col_status = unique_nearest(col_headers)
        axes["row_only_rivals"]["nonempty" if row else "empty"] += 1
        axes["column_only_rivals"]["nonempty" if col else "empty"] += 1
        axes["row_attachment"][row_status] += 1
        axes["column_attachment"][col_status] += 1
        if not row or not col:
            assign("missing_rival_axis", table)
            continue
        if row_id is None or col_id is None:
            assign("missing_or_tied_role_attachment", table)
            continue

        assign("eligible", table)
        axes["row_attachment_role"][table.cells[row_id].role] += 1
        axes["column_attachment_role"][table.cells[col_id].role] += 1
        table_counts[table_id] += 1
        widths.append(len(table.cells))
        lane_widths["row_only_rivals"].append(len(row))
        lane_widths["column_only_rivals"].append(len(col))

    require(sum(result.values()) == len(questions), "question-denominator-reconciliation")
    return result, attrition_by_kind, by_question_type, table_counts, axes, widths, lane_widths


def group_census(tables, represented_tables, published_groups):
    dense_to_sparse = defaultdict(set)
    sparse_to_dense = defaultdict(set)
    for table in tables.values():
        dense_to_sparse[table.dense_group].add(table.sparse_group)
        sparse_to_dense[table.sparse_group].add(table.dense_group)
    equivalent = all(len(groups) == 1 for groups in dense_to_sparse.values()) and all(
        len(groups) == 1 for groups in sparse_to_dense.values()
    )
    verified = equivalent and len(dense_to_sparse) == len(sparse_to_dense) == published_groups
    represented = [tables[idx] for idx in represented_tables]
    return {
        "publisher_reported_dev_groups": published_groups,
        "publisher_group_ids_present": False,
        "dense_position_groups": len(dense_to_sparse),
        "sparse_position_groups": len(sparse_to_dense),
        "position_group_partitions_agree": equivalent,
        "table_type_refined_position_groups": len({
            (t.kind, t.dense_group) for t in tables.values()
        }),
        "represented_dense_position_groups": len({t.dense_group for t in represented}),
        "represented_sparse_position_groups": len({t.sparse_group for t in represented}),
        "represented_table_type_refined_position_groups": len({
            (t.kind, t.dense_group) for t in represented
        }),
        "author_group_rule_reproduced": verified,
    }


def counts(values):
    return {"min": min(values), "max": max(values), "sum": sum(values)} if values else {
        "min": None, "max": None, "sum": 0,
    }


def census(bodies, lock):
    expected = lock["denominators"]
    table_rows, extra_tables = author_records(
        decode(bodies[TABLES]), "table_id", TABLE_FIELDS, expected["tables"],
    )
    questions, extra_questions = author_records(
        decode(bodies[QUESTIONS]), "question_id", QUESTION_FIELDS, expected["questions"],
    )
    tables = {idx: parse_table(row, expected["table_types"]) for idx, row in table_rows.items()}
    kinds = Counter(t.kind for t in tables.values())
    require(kinds == expected["table_types"], "published-table-type-denominators")
    result, attrition, qtypes, represented, axes, widths, lane_widths = question_census(
        questions, tables,
    )
    groups = group_census(tables, represented, expected["structural_groups"])
    floors = lock["required_floors"]
    qualification = {
        "eligible_question_units": result["eligible"] >= floors["eligible_questions"],
        "represented_source_tables": len(represented) >= floors["represented_tables"],
        "verified_author_structure_groups": (groups["author_group_rule_reproduced"]
            and groups["represented_dense_position_groups"] >= floors["represented_structural_groups"]),
    }
    return {
        "status": "development-source-census",
        "complete_publisher_question_rows": len(questions),
        "complete_publisher_tables": len(tables),
        "table_types": kinds,
        "publisher_question_type_counts": qtypes,
        "tables_with_extra_publisher_fields": extra_tables,
        "publisher_within_role_repeated_memberships": sum(t.within_role_repeats for t in tables.values()),
        "publisher_tables_with_within_role_repeats": sum(bool(t.within_role_repeats) for t in tables.values()),
        "questions_with_extra_publisher_fields": extra_questions,
        "complete_bank_logical_cell_count": sum(len(t.cells) for t in tables.values()),
        "complete_bank_physical_cell_count": sum(
            len(t.original_grid) * len(t.original_grid[0]) for t in tables.values()
        ),
        "question_dispositions": result,
        "question_dispositions_by_table_type": attrition,
        "eligible_question_units": result["eligible"],
        "represented_source_tables": len(represented),
        "represented_source_tables_by_type": Counter(tables[idx].kind for idx in represented),
        "layout_groups": groups,
        "diagnostic_axis_counts": axes,
        "eligible_full_bank_widths": counts(widths),
        "eligible_rival_lane_widths": {axis: counts(items) for axis, items in lane_widths.items()},
        "required_floors": floors,
        "qualification_checks": qualification,
        "source_qualification_passed": all(qualification.values()),
    }


def write_safe(directory, value):
    try:
        directory.mkdir(mode=0o700, exist_ok=False)
        fd = os.open(directory / "census.safe.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            raw = canonical_json(value)
            stream.write(raw)
        print(json.dumps({"status": value["status"], "census_sha256": sha256(raw)}))
    except OSError:
        raise ScopeStop("fresh-output-required") from None


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", required=True, type=Path)
    cli.add_argument("--manifest-sha256", required=True)
    cli.add_argument("--stage-sha256", required=True)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    try:
        stage = Path(__file__).resolve().parent
        lock = verify_stage(stage, args.stage_sha256)
        require(not args.output.exists() and not args.output.is_symlink(), "fresh-output-required")
        bodies, pins = verified_capture(args.input, args.manifest_sha256, lock)
        record = {
            "study": STUDY,
            "scope": ROLE,
            "stage_sha256": args.stage_sha256,
            "source_manifest_sha256": args.manifest_sha256,
            "publisher_commit": lock["publisher_commit"],
            "source_object_sha256": pins,
            "author_training_or_test_opened": False,
            "raw_rows_emitted": False,
            "model_executed": False,
            "future_scoring_authorized": False,
        }
        try:
            record.update(census(bodies, lock))
        except ScopeStop as stop:
            record.update({"status": "source-schema-stop", "stop_reason": str(stop),
                           "source_qualification_passed": False})
        write_safe(args.output, record)
        return 2 if record["status"] == "source-schema-stop" else 0
    except ScopeStop as stop:
        print(json.dumps({"status": "pre-census-stop", "stop_reason": str(stop)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
