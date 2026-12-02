"""Generated regression for signed support syntax diagnostics and quarantine."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import project_finqa_train_v3 as p


def stop(fn, code):
    try:
        fn()
    except p.Stop as error:
        assert str(error) == code, (str(error), code)
    else:
        raise AssertionError(code)


def rows_json(data):
    return [json.loads(line) for line in data.splitlines()]


def row(author, question, carrier, support="table_1"):
    return {"id": author, "pre_text": [carrier], "post_text": [],
            "table": [["Units", "Period"], ["One", "3"], ["Two", "4"]],
            "qa": {"question": question, "gold_inds": {support: "Private support label"}}}


def setup(v2, v1, core):
    raw_dev = core.encode([row("DEV/2020/page_1.pdf-1", "Generated dev question?", "Dev-side unique")])
    _, _, dev = v1.independently_checked_train(core, raw_dev, {"rows": 1})
    train = [
        row("DEV/2020/page_2.pdf-0", "Generated existing overlap.", "Sibling"),
        row("BAD/2021/page_1.pdf-1", "Generated malformed role?", "Bad", "table_-2"),
        row("BAD/2021/page_2.pdf-4", "Generated co-report role?", "Group"),
        row("LINK/2022/page_9.pdf-0", "GENERATED   co-report role?", "Distal group"),
    ]
    for i in range(36):
        train.append(row(f"OK{i}/2022/page_1.pdf-0", f"Generated safe role {i}?", f"Unique carrier {i}."))
    role = {**v1.TRAIN, "rows": len(train)}
    return dev, train, role


def main():
    v2, v1, core = p.load_stage()
    dev, train, role = setup(v2, v1, core)
    raw = core.encode(train)
    *_, census = v2.diagnosed(v1, core, dev, raw, role)
    assert census["eligible_for_whole_component_quarantine"] is False
    assert census["direct_malformed_rows"] == 1
    assert census["affected_train_components"] == 1 and census["added_excluded_train_rows"] == 3
    assert census["prior_overlap"]["full_transitive_train_rows_excluded"] == 1
    syntax = {"signed_negative_integer": 1}
    files, verified = p.project(v2, v1, core, dev, raw, role, census, syntax)
    assert verified["diagnosis_replayed_exactly"] is True and verified["signed_shape_replayed_exactly"] is True
    assert verified["both_graph_partitions_match"] is True
    assert verified["eligible_v1_fit_tuning_assignments_preserved"] is True
    assert verified["native_train_rows"] == 40 and verified["native_dev_rows_unmodified"] == 1
    assert verified["role_counts"]["excluded-malformed-support"]["questions"] == 3
    assert verified["role_counts"]["excluded-dev-overlap"]["questions"] == 1
    assert all(not any(results.values()) for results in verified["residual_cross_role_keys_by_type"].values())
    ledger = rows_json(files["owner-train-group-index.jsonl"])
    assert list(range(40)) == [entry["source_ordinal"] for entry in ledger]
    assert [entry["assignment"] for entry in ledger[:4]] == [
        "excluded-dev-overlap", "excluded-malformed-support", "excluded-malformed-support",
        "excluded-malformed-support"]
    assert len({entry["component_sha256"] for entry in ledger[1:4]}) == 1
    assert all(b"table_-2" not in value for value in files.values())
    assert all(len(rows_json(files[f"{name}-support-key.jsonl"])) ==
               len(rows_json(files[f"{name}-blind-wire.jsonl"])) for name in ("fit", "tuning"))

    stop(lambda: p.project(v2, v1, core, dev, raw, role, {**census, "direct_malformed_rows": 2}, syntax),
         "frozen-count-only-diagnosis-mismatch")
    stop(lambda: p.project(v2, v1, core, dev, raw, role, census, {"signed_negative_integer": 2}),
         "signed-support-count-or-cap")

    cases = [("table_-0", "out-of-scope-support-syntax"),
             ("table_01", "out-of-scope-support-syntax"),
             ("table_19", "out-of-scope-support-reason"),
             ("body_-4", "out-of-scope-support-reason"),
             ("unsupported", "out-of-scope-support-reason")]
    for bad_label, error in cases:
        mutated = deepcopy(train)
        mutated[1]["qa"]["gold_inds"] = {bad_label: "Private support label"}
        bad = core.encode(mutated)
        *_, fresh = v2.diagnosed(v1, core, dev, bad, role)
        stop(lambda: p.project(v2, v1, core, dev, bad, role, fresh, syntax), error)
    mutated = deepcopy(train)
    mutated[1]["qa"]["gold_inds"] = {"table_-2": []}
    wrong_payload = core.encode(mutated)
    *_, fresh = v2.diagnosed(v1, core, dev, wrong_payload, role)
    stop(lambda: p.project(v2, v1, core, dev, wrong_payload, role, fresh, syntax),
         "out-of-scope-support-reason")

    with TemporaryDirectory(prefix="finqa-quarantine-generated-") as directory:
        root = Path(directory).resolve()
        with patch.object(p, "load_stage", return_value=(v2, v1, core)), patch.object(
                p, "read_frozen_census", return_value=(census, syntax)), patch.object(
                v2, "identities", return_value=(dev, raw, {})), patch.object(v1, "TRAIN", role):
            _, complete = p.run(SimpleNamespace(diagnosis=None, syntax=None, output=root / "complete"))
            assert complete["status"] == "train_roles_verified_after_whole_component_quarantine"
            assert complete["private_wires_written"]
            assert complete["census"] == verified
            assert all((root / "complete/owner-private" / path).read_bytes() == value
                       for path, value in files.items())
        with patch.object(p, "load_stage", return_value=(v2, v1, core)), patch.object(
                p, "read_frozen_census", return_value=(census, {})), patch.object(
                v2, "identities", return_value=(dev, raw, {})), patch.object(v1, "TRAIN", role):
            _, rejected = p.run(SimpleNamespace(diagnosis=None, syntax=None, output=root / "rejected"))
            assert rejected["status"] == "stopped_before_quarantine_projection"
            assert not rejected["private_wires_written"]
            assert {path.name for path in (root / "rejected").iterdir()} == {"source.safe.json"}

    print(core.encode({"all_passed": True, "generated_only": True, "native_source_accessed": False,
                       "direct_malformed": 1, "propagated_malformed_exclusions": 3,
                       "baseline_exclusions": 1, "safe_fit_tuning_rows": 36,
                       "independent_graph_replay": True, "gold_labels_emitted": False}).decode(), end="")


if __name__ == "__main__":
    main()
