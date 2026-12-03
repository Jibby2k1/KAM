"""Generated-only E666 exact ancestry and matched assignment controls."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import tempfile

import census_e666 as e


def table(idx, height, width=3):
    coords = [[r * width + c for c in range(width)] for r in range(height)]
    return {"table_id": idx, "table_type": "hierarchical", "file_name": "file-" + idx,
            "cell_ID_matrix": coords,
            "chinese_cell_value_list": [idx + "-合成" + str(j) for r in coords for j in r],
            "english_cell_value_list": ["unused"] * (height * width),
            "row_attribute": [row[0] for row in coords[1:]], "row_index": [],
            "column_attribute": coords[0][1:], "column_index": []}


def qs(row, n, phrases=None):
    grid = row["cell_ID_matrix"]
    targets = [grid[1][1], grid[2][2]][:n]
    return [{"question_id": row["table_id"] + "q" + str(j), "table_id": row["table_id"],
             "file_name": row["file_name"], "question_type": "single_cell",
             "answer_cell_list": [target], "chinese_question": (phrases or
                 [row["table_id"] + "哪些数据中的合成甲", row["table_id"] + "合成乙"])[j],
             "english_question": "unused"} for j, target in enumerate(targets)]


def toy_lock():
    return {
        "study": "kam-e666-imtqa-native-observation-source-v1",
        "publisher_commit": "generated",
        "publisher_raw_base": "offline-generated/",
        "fit_tune_assignment_domain": "kam-e666-project-train-components-v1",
        "gadget_choice_domain": "kam-e666-native-rectangle-match-v1",
        "mixed_choice_domain": "kam-e666-mixed-whole-gadget-v1",
        "minimum": {"fit": {"gadgets": 2, "tables": 2, "components": 2},
                    "tune": {"gadgets": 2, "tables": 2, "components": 2},
                    "assessment": {"endpoints": 2, "tables": 2, "components": 2}},
    }


def fittune_ids(lock, needed_fit, needed_tune):
    fit, tune = [], []
    for idx in range(128):
        key = "sample-" + str(idx)
        h = e.key_hash(lock["fit_tune_assignment_domain"], [key])
        bucket = tune if int(h[:16], 16) % 4 == 0 else fit
        bucket.append(key)
        if len(fit) >= needed_fit and len(tune) >= needed_tune:
            return fit[:needed_fit], tune[:needed_tune]
    raise AssertionError("missing generated assignments")


def bodies_from(data, lock):
    lock["published_table_type_counts"] = {}
    lock["published_objects"] = {}
    bodies = {}
    for role, prefix in e.ORIGINAL_ROLES.items():
        tbl, batch = data[role]
        lock["published_table_type_counts"][role] = dict(Counter(x["table_type"] for x in tbl))
        for tag, entries in (("tables", tbl), ("questions", batch)):
            name = prefix + "_" + tag + ".json"
            raw = e.compact(entries)
            lock["published_objects"][name] = {
                "rows": len(entries), "bytes": len(raw), "git_blob_sha1": e.g.git_blob_sha1(raw),
                "new_capture": name in {"train_questions.json", "test_questions.json", "test_tables.json"},
            }
            bodies[name] = raw
    return bodies


def generated_case():
    lock = toy_lock()
    fit, tune = fittune_ids(lock, 3, 2)
    training = [table(key, h) for h, key in enumerate((*fit, *tune), 3)]
    held = [table("held-one", 10), table("held-two", 11)]
    reserved = [table("reserved", 12)]
    data = {e.TRAIN: (training, [q for row in training for q in qs(row, 2)]),
            e.TEST: (held, [q for row in held for q in qs(row, 1)]),
            e.DEV: (reserved, qs(reserved[0], 1))}
    return data, lock


def fail(reason, function, *args):
    try:
        function(*args)
    except e.g.ScopeStop as error:
        assert str(error) == reason, (str(error), reason)
    else:
        raise AssertionError("missing refusal: " + reason)


def fixture():
    data, lock = generated_case()
    bodies = bodies_from(data, lock)
    positive = e.audit(bodies, lock, set(), {})
    assert positive["complete_capacity_passed"] and positive["complete_original_questions"] == 13
    fit = positive["role_capacities"]["fit"]
    assert fit["gadgets"] == 2 and fit["odd_gadgets_omitted_all_arms"] == 1
    assert fit["mixed_row_gadgets"] == fit["mixed_column_gadgets"] == 1
    assert positive["role_capacities"]["assessment"]["endpoints"] == 2

    first = data[e.TRAIN][0][0]
    native = e.g.parse_table(first, {"hierarchical"})
    rawq = [(n, q["question_id"], q["chinese_question"], q["question_type"],
             tuple(q["answer_cell_list"])) for n, q in enumerate(qs(first, 2))]
    keys = e.endpoints(native, rawq)
    row = e.edge_gadgets((e.TRAIN, first["table_id"]), keys, lock)[0]
    assert row[3:] == (4, 8, 5, 7)
    assert e.edge_gadgets((e.TRAIN, first["table_id"]), keys[:1], lock) == []

    # Unselected dev question links a preeligibility whole train/test component.
    bridge = deepcopy(data)
    a = bridge[e.DEV][1][0]
    b = bridge[e.TRAIN][1][0]
    c = bridge[e.TEST][1][0]
    a["chinese_question"], b["chinese_question"] = " ＡＢ 合成 ", "ab  合成"
    c["chinese_question"] = b["chinese_question"]
    overlap = e.audit(bodies_from(bridge, lock), lock, set(), {})
    reasons = overlap["preeligibility_component_exclusion_reasons_nonexclusive"]
    assert reasons["development-reserved"] == reasons["mixed-official-train-test"] == 1
    assert overlap["role_capacities"]["assessment"]["endpoints"] == 1

    # A malformed role reference cannot hide a matching geometry bridge.
    bad = deepcopy(data)
    invalid = bad[e.TRAIN][0][0]
    invalid["row_attribute"] += [False]
    earlier_test = bad[e.TEST][0][0]
    replacement = table(earlier_test["table_id"], len(invalid["cell_ID_matrix"]))
    bad[e.TEST][0][0] = replacement
    bad[e.TEST][1][0] = qs(replacement, 1)[0]
    bad_summary = e.audit(bodies_from(bad, lock), lock, set(), {})
    assert bad_summary["shared_graph_key_counts"]["unresolved-role-exact-layout-envelope"] >= 1
    assert bad_summary["role_capacities"]["assessment"]["endpoints"] == 1
    assert bad_summary["source_role_geometry_annotations"][e.TRAIN]["unresolved_role_id"] == 1

    bodies = bodies_from(data, lock)
    digest = e.key_hash("question-normalized", e.normalized(data[e.TEST][1][0]["chinese_question"]))
    history_summary = e.audit(bodies, lock, {("question-normalized", digest)}, {})
    assert history_summary["role_capacities"]["assessment"]["endpoints"] == 1
    assert history_summary["preeligibility_component_exclusion_reasons_nonexclusive"]["prior-kam-match"] == 1
    assert not history_summary["complete_capacity_passed"]

    # Cross role archive contamination is rejected before any selected parse.
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        newer = {name: spec for name, spec in lock["published_objects"].items() if spec["new_capture"]}
        objects = {name: {"url": lock["publisher_raw_base"] + name, "bytes": spec["bytes"],
                          "git_blob_sha1": spec["git_blob_sha1"], "sha256": e.g.sha256(bodies[name])}
                   for name, spec in newer.items()}
        usable = {"study": lock["study"], "scope": "original-train-and-test-source-census",
                  "publisher_commit": "generated", "c_uda_computational_use_confirmed": True,
                  "objects": objects}
        for name in newer:
            path = root / name
            path.write_bytes(bodies[name])
            path.chmod(0o600)
        manifest = root / "source-manifest.json"
        raw = e.compact(usable)
        manifest.write_bytes(raw)
        manifest.chmod(0o600)
        assert e.load_acquired(root, e.g.sha256(raw), lock) == {name: bodies[name] for name in newer}
        contaminated = deepcopy(usable)
        contaminated["objects"]["dev_tables.json"] = objects["test_tables.json"]
        raw = e.compact(contaminated)
        manifest.write_bytes(raw)
        fail("e666-exact-new-object-set", e.load_acquired, root, e.g.sha256(raw), lock)

    return {"status": "generated-source-fixture-pass", "generated_capacity_example": positive,
            "original_rows_or_labels_opened": False, "exact_mixed_role_reservation": True,
            "native_geometry_rectangle_edges_rechecked": True,
            "invalid_role_quarantine_connects_layout": True, "history_and_capture_stops_replayed": True}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--emit", type=Path, required=True)
    args = cli.parse_args()
    with args.emit.open("xb") as handle:
        handle.write(e.g.canonical_json(fixture()))


if __name__ == "__main__":
    main()
