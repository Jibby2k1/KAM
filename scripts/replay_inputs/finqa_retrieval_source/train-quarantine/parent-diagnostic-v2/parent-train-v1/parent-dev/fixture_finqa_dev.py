"""Generated positive and negative cases for the FinQA owner-local source gate."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import admit_finqa_dev as a


def calls_fail(fn, code):
    try:
        fn()
    except a.Stop as error:
        assert str(error) == code, (str(error), code)
    else:
        raise AssertionError(code)


def sample():
    def record(uid, question, support, target):
        return {
            "id": uid, "pre_text": ["Generated context.", "Repeated note."],
            "post_text": ["Repeated note."],
            "table": [["USD", "  prior year", "current year "],
                      ["Widgets", "10", "25"], ["Gadgets", "7", "22"], ["Empty", ""]],
            "qa": {"question": question, "program": "subtract(25, 10)", "exe_ans": target,
                   "gold_inds": {slot: "ANNOTATION_ONLY_NEVER_MODEL" for slot in support}},
            "table_retrieved": [{"ind": "table_0", "score": "CACHE_TAG_NEVER_MODEL"}],
            "model_input": "CACHED_INPUT_NEVER_MODEL",
        }

    out = [
        record("SYN/2020/page_1.pdf-0", "Generated question about widgets?", ["table_1"], 15),
        record("SYN/2020/page_1.pdf-1", "Generated question about gadgets?", ["table_2"], 21),
        record("ALT/2019/page_1.pdf-0", "Generated question with four required facts?",
               ["text_0", "text_2", "table_0", "table_1"], 37),
        record("OTHER/2021/page_7.pdf-1", "Generated question on a separate report?", ["table_0"], 0),
    ]
    out[-1]["pre_text"][0] = "Different generated context."
    return out


def run_generated(items, authority, matching):
    return a.materialize(a.encode(items), authority, matching)


def main():
    lock = a.load_lock()
    items = sample()
    raw = a.encode(items)
    authority = {"name": "official-development", "rows": len(items), "bytes": len(raw),
                 "git_blob_sha1": a.git_sha(raw)}
    matching = lock["paired_source"]
    private, safe = run_generated(items, authority, matching)
    row_wire = [json.loads(line) for line in private["blind-wire.jsonl"].splitlines()]
    row_grade = [json.loads(line) for line in private["owner-grade-key.jsonl"].splitlines()]
    assert [row["ordinal"] for row in row_wire] == list(range(4))
    assert [row["ordinal"] for row in row_grade] == list(range(4))
    assert [len(row["candidates"]) for row in row_wire] == [7] * 4
    assert [row["zone"] for row in row_wire[0]["candidates"]] == ["pre", "pre", "post"] + ["table"] * 4
    assert row_wire[0]["candidates"][4]["author_text"] == "USD the Widgets of prior year is 10 ; the Widgets of current year is 25 ;"
    assert row_wire[0]["candidates"][3]["row_label"] == "USD"
    assert row_wire[0]["candidates"][6]["cells"] == [""]
    assert row_grade[0]["gold_ordinals"] == [4] and row_grade[1]["gold_ordinals"] == [5]
    assert safe["questions_gold_arity_exceeds_three"] == 1 and safe["ordered_candidate_instances"] == 28
    assert safe["groups"]["company_year_reports"] == 3 and safe["groups"]["strict_report_components"] == 2
    assert safe["groups"]["normalized_inventories_shared_across_reports"] == 1
    assert safe["native_twins"]["greedy_disjoint_pairs"] == 1 and not safe["native_twins"]["structural_floor_pass"]
    assert safe["questions_with_duplicate_candidate_surface"] == 4
    assert not safe["groups"]["train_dev_overlap_measured"]
    for tag in (b"ANNOTATION_ONLY", b"CACHE_TAG", b"CACHED_INPUT", b"gold_inds", b"exe_ans",
                b"table_retrieved", b"program", b"author_id", b"SYN/2020"):
        assert tag not in private["blind-wire.jsonl"]
    assert b'program' not in private["address-only-intervention.json"]
    assert b'exe_ans' not in private["address-only-intervention.json"]

    shifted = deepcopy(items)
    shifted[0]["qa"]["gold_inds"] = {"table_2": "CHANGED_ANNOTATION"}
    shifted[0]["qa"]["program"] = "add(7, 22)"
    shifted[0]["qa"]["exe_ans"] = 29
    shifted[0]["table_retrieved"] = []
    changed, _ = run_generated(shifted, authority, matching)
    assert changed["owner-grade-key.jsonl"] != private["owner-grade-key.jsonl"]
    assert changed["blind-wire.jsonl"] == private["blind-wire.jsonl"]
    assert changed["owner-group-index.jsonl"] == private["owner-group-index.jsonl"]
    erased = deepcopy(items)
    for row in erased:
        row["qa"] = {"question": row["qa"]["question"]}
    _, blind_only = a.make_items(a.encode(erased), len(items))
    assert b"".join(a.encode({"ordinal": item.ordinal, **item.carrier}) for item in blind_only) == changed["blind-wire.jsonl"]
    calls_fail(lambda: run_generated(erased, authority, matching), "source-text-type")

    def changed_at(change):
        mutated = deepcopy(items)
        change(mutated[0])
        return mutated

    bad_cases = [
        (lambda x: x["qa"].update(gold_inds={"table_17": "absent"}), "publisher-support-id-outside-inventory"),
        (lambda x: x["qa"].update(gold_inds={"table_01": "noncanonical"}), "publisher-support-id-outside-inventory"),
        (lambda x: x["qa"].update(gold_inds={"text_-1": "negative"}), "publisher-support-id-outside-inventory"),
        (lambda x: x["qa"].update(gold_inds={"text_1": [1]}), "publisher-support-payload-type"),
        (lambda x: x["qa"].update(exe_ans=True), "publisher-answer-type"),
        (lambda x: x["qa"].update(exe_ans=10**401), "publisher-answer-type"),
        (lambda x: x["table"][1].append("2.5"), "unmatched-nonempty-table-cell-unsupported"),
        (lambda x: x["table"].insert(0, []), "source-table-row"),
        (lambda x: x.update(id="UNRESOLVED"), "unresolved-report-id"),
        (lambda x: x.update(id=items[1]["id"]), "duplicate-author-question-id"),
        (lambda x: x["pre_text"].append(1), "source-text-type"),
    ]
    for modify, stop in bad_cases:
        calls_fail(lambda: run_generated(changed_at(modify), authority, matching), stop)
    calls_fail(lambda: run_generated(items[:-1], authority, matching), "full-development-denominator")
    calls_fail(lambda: a.decode(b'{"id":"1","id":"2"}'), "duplicate-json-field")
    calls_fail(lambda: a.decode(b'{"exe_ans":NaN}'), "nonfinite-json")

    with TemporaryDirectory(prefix="finqa-generated-owner-") as directory:
        root = Path(directory).resolve()
        path = root / "generated-owner-source.json"
        path.write_bytes(raw)
        path.chmod(0o600)
        sha = a.sha256(raw)
        assert a.open_owner_source(path, authority, sha) == raw
        calls_fail(lambda: a.open_owner_source(path, authority, "0" * 64), "pinned-source-object")
        calls_fail(lambda: a.open_owner_source(path, lock["allowed_role"], sha), "pinned-source-size")
        calls_fail(lambda: a.open_owner_source(path, {**authority, "git_blob_sha1": "0" * 40}, sha),
                   "pinned-source-object")
        path.chmod(0o644)
        calls_fail(lambda: a.open_owner_source(path, authority, sha), "owner-source-custody")
        path.chmod(0o600)
        args = SimpleNamespace(input=path, output=root / "passed", source_sha256=sha)
        with patch.object(a, "load_lock", return_value={**lock, "allowed_role": authority}):
            out = a.run(args)
        assert out["status"] == "complete_development_source_projection"
        assert not out["prediction_opened"] and not out["train_opened"] and not out["test_opened"]
        assert (args.output.stat().st_mode & 0o777) == 0o700
        assert (args.output / "owner-private").stat().st_mode & 0o777 == 0o700
        assert set(x.name for x in (args.output / "owner-private").iterdir()) == set(private)
        for name, expected in private.items():
            file = args.output / "owner-private" / name
            assert file.stat().st_mode & 0o777 == 0o600
            assert file.read_bytes() == expected and a.sha256(expected) == out["artifacts"][name]
        calls_fail(lambda: a.owner_output(args.output, {}, {}), "owner-output-must-be-fresh")

        invalid_items = changed_at(lambda x: x["qa"].update(gold_inds={"table_99": "absent"}))
        bad = a.encode(invalid_items)
        bad_path = root / "generated-invalid.json"
        bad_path.write_bytes(bad)
        bad_path.chmod(0o600)
        bad_role = {**authority, "bytes": len(bad), "git_blob_sha1": a.git_sha(bad)}
        args = SimpleNamespace(input=bad_path, output=root / "stopped", source_sha256=a.sha256(bad))
        with patch.object(a, "load_lock", return_value={**lock, "allowed_role": bad_role}):
            out = a.run(args)
        assert out["status"] == "stopped_before_carrier" and not out["private_wires_written"]
        assert {x.name for x in args.output.iterdir()} == {"source.safe.json"}

    print(a.encode({"generated_only": True, "source_or_prediction_opened": False,
                    "synthetic_full_denominator": safe["questions"], "mutated_labels_wire_byte_identity": True,
                    "replayed_ordinal_inventory": safe["ordered_candidate_instances"], "negative_cases": 21,
                    "tested_same_pool_opposite_native_roles": True, "all_passed": True}).decode(), end="")


if __name__ == "__main__":
    main()
