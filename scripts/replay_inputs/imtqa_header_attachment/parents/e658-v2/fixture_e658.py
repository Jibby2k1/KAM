"""Independent generated reference witnesses for the E658 count-only parser."""

import argparse
from collections import Counter
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import tempfile

import qualify_e658 as e658


KINDS = ("vertical", "horizontal", "hierarchical", "complex")


def make_table(index, layout=0, kind=None):
    height, width = 3 + layout // 4, 3 + layout % 4
    matrix = [[r * width + c for c in range(width)] for r in range(height)]
    return {
        "table_id": "generated-table-" + str(index), "table_type": kind or KINDS[index % 4],
        "file_name": "generated-file-" + str(index), "cell_ID_matrix": matrix,
        "chinese_cell_value_list": [str(i) for i in range(height * width)],
        "english_cell_value_list": ["unused"] * (height * width),
        "row_attribute": [matrix[1][0]], "column_attribute": [matrix[0][1]],
        "row_index": [], "column_index": [],
    }


def make_question(table, index, *, target=None, kind="single_cell"):
    matrix = table["cell_ID_matrix"]
    return {
        "question_id": table["table_id"] + "-question-" + str(index), "table_id": table["table_id"],
        "file_name": table["file_name"], "chinese_question": "生成问题" + str(index),
        "english_question": "unused",
        "answer_cell_list": [matrix[1][1] if target is None else target], "question_type": kind,
    }


def make_roster():
    tables = [make_table(index, layout=index % 12) for index in range(25)]
    questions = [make_question(table, index) for table in tables for index in range(4)]
    return tables, questions


def generated_capture(tables, questions, expected_groups=12):
    bodies = {e658.TABLES: json.dumps(tables, ensure_ascii=False).encode("utf-8"),
              e658.QUESTIONS: json.dumps(questions, ensure_ascii=False).encode("utf-8")}
    table_rows = tables if isinstance(tables, list) else list(tables.values())
    objects = {
        name: {"url": "offline-fixture/" + name, "bytes": len(raw),
               "git_blob_sha1": e658.git_blob_sha1(raw)} for name, raw in bodies.items()
    }
    lock = {
        "publisher_commit": "generated-fixture",
        "objects": objects,
        "denominators": {
            "questions": len(questions), "tables": len(tables), "structural_groups": expected_groups,
            "table_types": Counter(row["table_type"] for row in table_rows),
        },
        "required_floors": {"eligible_questions": 100, "represented_tables": 25,
                            "represented_structural_groups": 12},
    }
    manifest = {
        "study": e658.STUDY, "scope": e658.ROLE,
        "publisher_commit": lock["publisher_commit"], "c_uda_computational_use_confirmed": True,
        "objects": {name: {**objects[name], "sha256": e658.sha256(raw)} for name, raw in bodies.items()},
    }
    return bodies, lock, manifest


def must_stop(expected, function, *args):
    try:
        function(*args)
    except e658.ScopeStop as stop:
        assert str(stop) == expected, (str(stop), expected)
    else:
        raise AssertionError("missing typed rejection: " + expected)


def independent_geometry(row, target):
    grid = row["cell_ID_matrix"]
    coords = {cid: {(rr, cc) for rr, cc in product(range(len(grid)), range(len(grid[0])))
                    if grid[rr][cc] == cid} for cid in set(sum(grid, []))}
    author_labels = {idx: role for role in ("row_attribute", "row_index",
                                           "column_attribute", "column_index")
                     for idx in row[role]}
    by_alignment = [set(), set()]
    by_attachment = [set(), set()]
    for axis in (0, 1):
        other = 1 - axis
        tgt_axis = {p[axis] for p in coords[target]}
        tgt_other = {p[other] for p in coords[target]}
        roles = ("row_attribute", "row_index") if axis == 0 else ("column_attribute", "column_index")
        for idx, cells in coords.items():
            value = row["chinese_cell_value_list"][idx]
            if idx == target or value is None or not str(value).strip():
                continue
            axis_positions = {p[axis] for p in cells}
            other_positions = {p[other] for p in cells}
            assert axis_positions and other_positions
            if tgt_other.isdisjoint(other_positions):
                if idx not in author_labels and tgt_axis & axis_positions:
                    by_alignment[axis].add(idx)
                if author_labels.get(idx) in roles and tgt_axis <= axis_positions:
                    distance = min(abs(x - y) for x in tgt_other for y in other_positions) - 1
                    by_attachment[axis].add((distance, idx))
    return [*by_alignment, *by_attachment]


def rect_merge(table, cells):
    grid = table["cell_ID_matrix"]
    target = grid[cells[0][0]][cells[0][1]]
    original = {grid[r][c] for r, c in cells}
    old_values = table["chinese_cell_value_list"]
    ids = [target if idx in original else idx for row in grid for idx in row]
    distinct_ids = list(dict.fromkeys(ids))
    new_idx = {old: new for new, old in enumerate(distinct_ids)}
    table["chinese_cell_value_list"] = [old_values[idx] for idx in distinct_ids]
    table["english_cell_value_list"] = ["unused"] * len(distinct_ids)
    width = len(grid[0])
    table["cell_ID_matrix"] = [[new_idx[idx] for idx in ids[i:i + width]]
                               for i in range(0, len(ids), width)]
    for role in e658.ROLES:
        table[role] = [new_idx[target if idx in original else idx] for idx in table[role]]


def test_cells():
    cases = [make_table(0, layout) for layout in range(12)]
    merged = make_table(100, 7)
    rect_merge(merged, [(1, 2), (1, 3)])
    cases.append(merged)
    broad = make_table(100, 7)
    rect_merge(broad, [(1, 1), (2, 1)])
    cases.append(broad)

    checks = 0
    for source in cases:
        parsed = e658.parse_table(source, KINDS)
        assert list(parsed.cells) == list(dict.fromkeys(sum(source["cell_ID_matrix"], [])))
        for idx, cell in parsed.cells.items():
            if cell.role != "pure_data":
                continue
            want = independent_geometry(source, idx)
            actual = [set(lane) for lane in e658.target_geometry(parsed, cell)]
            assert actual == want
            checks += 1

    grid = merged["cell_ID_matrix"]
    parsed = e658.parse_table(merged, KINDS)
    rr, cr, _, _ = e658.target_geometry(parsed, parsed.cells[grid[1][1]])
    assert grid[1][2] == grid[1][3] and rr.count(grid[1][2]) == 1
    assert grid[1][2] not in cr and len(parsed.cells) == len(sum(grid, [])) - 1

    grid = broad["cell_ID_matrix"]
    parsed = e658.parse_table(broad, KINDS)
    _, _, row_profiles, col_profiles = e658.target_geometry(parsed, parsed.cells[grid[1][1]])
    assert row_profiles == [] and e658.unique_nearest(col_profiles)[1] == "unique"

    diagonal = make_table(0, 6)
    rect_merge(diagonal, [(1, 2), (2, 3)])
    must_stop("publisher-merged-cell-nonrectangular", e658.parse_table, diagonal, KINDS)

    ambiguous = make_table(0, 2)
    grid = ambiguous["cell_ID_matrix"]
    ambiguous["row_index"] = [grid[1][2]]
    parsed = e658.parse_table(ambiguous, KINDS)
    rr, cr, row_profiles, col_profiles = e658.target_geometry(parsed, parsed.cells[grid[1][1]])
    assert rr and cr and e658.unique_nearest(row_profiles) == (None, "tie")
    assert e658.unique_nearest(col_profiles) == (grid[0][1], "unique")
    assert grid[1][2] not in rr

    duplicated_role = make_table(0)
    duplicated_role["column_index"] = list(duplicated_role["row_attribute"])
    must_stop("publisher-role-cell-id-cross-role", e658.parse_table, duplicated_role, KINDS)
    unknown = make_table(0)
    unknown["row_attribute"] += [len(unknown["chinese_cell_value_list"])]
    must_stop("publisher-role-cell-id-outside-bank", e658.parse_table, unknown, KINDS)
    non_integer = make_table(0)
    non_integer["row_attribute"] += [True]
    must_stop("publisher-role-cell-id-type", e658.parse_table, non_integer, KINDS)
    reshaped = deepcopy(ambiguous)
    reshaped["cell_ID_matrix"][1].pop()
    must_stop("publisher-grid-shape", e658.parse_table, reshaped, KINDS)
    return checks


def test_census():
    tables, questions = make_roster()
    bodies, lock, _ = generated_capture(tables, questions)
    positive = e658.census(bodies, lock)
    assert positive["qualification_checks"] == dict.fromkeys(positive["qualification_checks"], True)
    assert positive["source_qualification_passed"]
    assert positive["eligible_question_units"] == 100
    assert positive["represented_source_tables"] == 25
    assert positive["layout_groups"]["dense_position_groups"] == 12
    assert positive["layout_groups"]["represented_dense_position_groups"] == 12

    repeated = deepcopy(tables)
    repeated[0]["row_attribute"] += repeated[0]["row_attribute"]
    repeated_bodies, repeat_lock, _ = generated_capture(repeated, questions)
    repeated_membership = e658.census(repeated_bodies, repeat_lock)
    assert repeated_membership.pop("publisher_within_role_repeated_memberships") == 1
    assert repeated_membership.pop("publisher_tables_with_within_role_repeats") == 1
    assert repeated_membership == {
        key: value for key, value in positive.items()
        if key not in {"publisher_within_role_repeated_memberships",
                       "publisher_tables_with_within_role_repeats"}
    }

    objects, map_lock, _ = generated_capture(
        {t["table_id"]: t for t in tables}, {q["question_id"]: q for q in questions},
    )
    assert e658.census(objects, map_lock) == positive
    objects, bad_layout_lock, _ = generated_capture(tables, questions, expected_groups=13)
    wrong_groups = e658.census(objects, bad_layout_lock)
    assert not wrong_groups["source_qualification_passed"]
    assert wrong_groups["qualification_checks"] == {
        "eligible_question_units": True, "represented_source_tables": True,
        "verified_author_structure_groups": False,
    }

    # A cell role moves from the row-axis lane to the column-axis lane with its text untouched.
    role_control = deepcopy(tables)
    role_control[0]["column_index"] = role_control[0]["row_attribute"]
    role_control[0]["row_attribute"] = []
    objects, role_lock, _ = generated_capture(role_control, questions, expected_groups=13)
    role_loss = e658.census(objects, role_lock)
    assert role_loss["question_dispositions"]["missing_or_tied_role_attachment"] == 4

    generated = deepcopy(questions)
    generated += [make_question(tables[0], 10), make_question(tables[0], 11),
                  make_question(tables[0], 12), make_question(tables[0], 13, target=999999)]
    generated[-4]["chinese_question"] = generated[0]["chinese_question"]
    generated[-3]["chinese_question"] = generated[1]["chinese_question"]
    generated[-3]["answer_cell_list"] = [0]
    generated[-2]["question_type"] = "arbitrary_cells"
    objects, duplicate_lock, _ = generated_capture(tables, generated)
    duplicate = e658.census(objects, duplicate_lock)
    assert duplicate["question_dispositions"] == {
        "eligible": 99, "duplicate_wording_same_labels": 1, "duplicate_wording_conflicting_labels": 2,
        "not_single_author_answer_cell": 1, "author_answer_id_outside_bank": 1,
    }
    assert duplicate["complete_publisher_question_rows"] == 104
    generated[0]["file_name"] += "-different-original-filename"
    objects, bad_join_lock, _ = generated_capture(tables, generated)
    must_stop("publisher-question-table-join", e658.census, objects, bad_join_lock)
    must_stop("duplicate-json-key", e658.decode, b'{"k":1,"k":2}')
    must_stop("nonfinite-json-constant", e658.decode, b'NaN')
    return positive


def test_custody():
    tables, questions = make_roster()
    bodies, lock, manifest = generated_capture(tables, questions)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        manifest_path = directory / e658.MANIFEST

        def write_manifest(value):
            raw = e658.canonical_json(value)
            manifest_path.write_bytes(raw)
            manifest_path.chmod(0o600)
            return e658.sha256(raw)

        for name, raw in bodies.items():
            (directory / name).write_bytes(raw)
            (directory / name).chmod(0o600)
        correct_pin = write_manifest(manifest)
        actual, digests = e658.verified_capture(directory, correct_pin, lock)
        assert actual == bodies and digests == {name: e658.sha256(raw) for name, raw in bodies.items()}
        must_stop("capture-manifest-pin", e658.verified_capture, directory, "0" * 64, lock)

        contaminated = deepcopy(manifest)
        contaminated["objects"]["train_questions.json"] = contaminated["objects"][e658.QUESTIONS]
        must_stop("capture-object-set", e658.verified_capture, directory,
                  write_manifest(contaminated), lock)

        wrong_scope = {**manifest, "scope": "official-test"}
        must_stop("capture-study-role-license", e658.verified_capture, directory,
                  write_manifest(wrong_scope), lock)
        no_license = {**manifest, "c_uda_computational_use_confirmed": False}
        must_stop("capture-study-role-license", e658.verified_capture, directory,
                  write_manifest(no_license), lock)

        misbound = deepcopy(manifest)
        obj = misbound["objects"][e658.TABLES]
        obj["url"] = "offline-fixture/unapproved-role.json"
        must_stop("capture-object-publisher-identity", e658.verified_capture, directory,
                  write_manifest(misbound), lock)
        correct_pin = write_manifest(manifest)
        (directory / e658.TABLES).chmod(0o644)
        must_stop("owner-input-file-custody", e658.verified_capture, directory, correct_pin, lock)
        (directory / e658.TABLES).chmod(0o600)
        table_raw = bodies[e658.TABLES]
        (directory / e658.TABLES).write_bytes(b'{' + table_raw[1:])
        must_stop("capture-object-byte-identity", e658.verified_capture, directory, correct_pin, lock)
        (directory / e658.TABLES).write_bytes(table_raw + b' ')
        must_stop("input-byte-cap", e658.verified_capture, directory, correct_pin, lock)
        (directory / e658.TABLES).write_bytes(table_raw)
        (directory / "test_tables.json").write_bytes(b'{"never-opened"}')
        assert e658.verified_capture(directory, correct_pin, lock)[0] == bodies


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--emit", required=True, type=Path)
    args = cli.parse_args()
    output = {
        "status": "generated-fixtures-pass",
        "independent_cell_geometry_cases": test_cells(),
        "generated_census": test_census(),
        "malformed_role_ambiguous_attachment_and_merge_checks": True,
        "same_words_and_original_provenance_checks": True,
        "repeated_exact_membership_equivalent_and_bad_id_categories_rejected": True,
        "immutable_development_only_custody_checks": True,
        "source_groups_closed_on_publisher_count_mismatch": True,
        "actual_source_opened": False,
    }
    test_custody()
    with args.emit.open("xb") as stream:
        stream.write(e658.canonical_json(output))


if __name__ == "__main__":
    main()
