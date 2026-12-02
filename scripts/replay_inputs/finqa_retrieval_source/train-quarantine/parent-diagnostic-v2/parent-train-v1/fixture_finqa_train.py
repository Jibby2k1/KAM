"""Generated verification for authenticated FinQA role grouping and exclusion."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import project_finqa_train as t


def load_lines(raw):
    return [json.loads(line) for line in raw.splitlines()]


def stop(fn, code, classes=(t.Stop,)):
    try:
        fn()
    except classes as error:
        assert str(error) == code, (str(error), code)
    else:
        raise AssertionError(code)


def record(id_value, question, name):
    return {
        "id": id_value, "pre_text": [name, "Sample repeated text."], "post_text": ["Sample repeated text."],
        "table": [["units", "prior", "CURRENT"], ["one", "10", "20"], ["two", "30", "40"]],
        "qa": {"question": question, "program": "subtract(20, 10)", "exe_ans": 10,
               "gold_inds": {"table_1": "GOLD_ANNOTATION"}},
        "model_input": "RETRIEVED_CACHE",
    }


def generated():
    dev = [
        record("OWNER/2001/page_1.pdf-1", "Who owns the reserve?", "Pool one."),
        record("HOLDER/2002/page_2.pdf-2", "Repeated ownership question?", "Pool two."),
    ]
    train = [
        record("OWNER/2001/page_1.pdf-1", "First same-report question?", "Same company, separate source."),
        record("OWNER/2001/page_3.pdf-0", "A transitive link?", "New page in the touched report."),
        record("LINK/2008/page_4.pdf-0", "  A TRANSITIVE   LINK?  ", "Question connects otherwise separate."),
        record("LINK/2008/page_9.pdf-0", "A sibling without direct overlap?", "Sibling linked by report."),
        record("POOL/2009/page_6.pdf-0", "A distinct address?", "  POOL ONE. "),
        record("NAME/2005/page_7.pdf-0", "repeated OWNERSHIP QUESTION?", "Direct question-only repeat."),
    ]
    for i in range(32):
        company = f"NOVEL{i}"
        train.append(record(f"{company}/2010/page_1.pdf-0", f"Generated unique question {i}?",
                            f"Inventory for generated report {i}."))
    train.append(record("NOVEL0/2010/page_2.pdf-0", "Second own question for novel zero?",
                        "Second page of novel zero."))
    return dev, train


def setup_dev(core, rows, folder):
    lock = core.load_lock()
    serialized = core.encode(rows)
    files, census = core.materialize(serialized, {"rows": len(rows)}, lock["paired_source"])
    safe = {"status": "complete_development_source_projection", "source_role": t.DEV["name"],
            "test_opened": False, "train_opened": False, "prediction_opened": False,
            "census": census, "artifacts": {name: t.digest(data) for name, data in files.items()}}
    core.owner_output(folder, safe, files)
    return t.digest(core.encode(safe))


def changed_input(core, input_dir, rows):
    raw = core.encode(rows)
    path = input_dir / "generated-owner-train.json"
    path.write_bytes(raw)
    path.chmod(0o600)
    return raw, path, {**t.TRAIN, "rows": len(rows), "bytes": len(raw),
                       "git_blob_sha1": core.git_sha(raw)}


def main():
    core = t.load_parent()
    dev_rows, train_rows = generated()
    with TemporaryDirectory(prefix="finqa-train-generated-") as path:
        root = Path(path).resolve()
        owner_dev = root / "frozen-dev"
        dev_pin = setup_dev(core, dev_rows, owner_dev)
        source_opened = []
        original_reader = t.private_artifact

        def record_reader(path, *args):
            source_opened.append(path.name)
            return original_reader(path, *args)

        with patch.object(t, "private_artifact", side_effect=record_reader):
            dev, count = t.frozen_dev(core, owner_dev, expected=dev_pin, question_count=len(dev_rows))
        assert source_opened == ["source.safe.json", "blind-wire.jsonl", "owner-group-index.jsonl"]
        assert count == 2
        stop(lambda: t.frozen_dev(core, owner_dev, expected="0" * 64, question_count=len(dev_rows)),
             "owner-parent-artifact-pin")
        stop(lambda: t.frozen_dev(core, owner_dev, expected=dev_pin, question_count=9), "frozen-dev-scope")

        raw, train_input, train_scope = changed_input(core, root, train_rows)
        capture = t.digest(raw)
        assert core.open_owner_source(train_input, train_scope, capture) == raw
        stop(lambda: core.open_owner_source(train_input, t.TRAIN, capture), "pinned-source-size", (core.Stop,))
        stop(lambda: core.open_owner_source(train_input, train_scope, "0" * 64), "pinned-source-object", (core.Stop,))
        products, census = t.projected(core, dev, count, raw, train_scope)
        overlap = census["train_dev_overlap"]
        assert overlap["independent_partition_replay"] is True
        assert overlap["full_transitive_train_rows_excluded"] == 6
        assert overlap["report_inventory_sensitivity_train_rows_excluded"] == 3
        assert overlap["additional_excluded_with_normalized_question_edges"] == 3
        assert overlap["direct_overlap_by_type"]["normalized_question"]["train_rows_with_direct_match"] == 1
        assert overlap["direct_overlap_by_type"]["normalized_inventory"]["train_rows_with_direct_match"] == 1
        assert overlap["direct_overlap_by_type"]["exact_inventory"]["train_rows_with_direct_match"] == 0
        assert overlap["direct_overlap_by_type"]["author_id"]["train_rows_with_direct_match"] == 1
        ledger = load_lines(products["owner-train-group-index.jsonl"])
        assert [row["source_ordinal"] for row in ledger] == list(range(len(train_rows)))
        assert all(row["assignment"] == "excluded-dev-overlap" and row["role_ordinal"] is None for row in ledger[:6])
        assert ledger[6]["role_ordinal"] == 0
        assert ledger[6]["assignment"] == ledger[-1]["assignment"]
        assert ledger[6]["component_sha256"] == ledger[-1]["component_sha256"]
        role_items = census["role_counts"]
        assert (role_items["fit"]["questions"] + role_items["tuning"]["questions"]
                + role_items["excluded-dev-overlap"]["questions"]) == len(train_rows)
        assert all(role_items[name]["questions"] > 0 for name in ("fit", "tuning"))
        for name in ("fit", "tuning"):
            wire = products[f"{name}-blind-wire.jsonl"]
            key = products[f"{name}-support-key.jsonl"]
            rows = load_lines(wire)
            keys = load_lines(key)
            assert len(rows) == len(keys) == role_items[name]["questions"]
            assert [row["ordinal"] for row in rows] == list(range(len(rows)))
            assert [row["ordinal"] for row in keys] == list(range(len(keys)))
            assert all(set(row) == {"ordinal", "question", "candidates"} for row in rows)
            assert all(set(row) == {"ordinal", "support_ordinals"} for row in keys)
            assert all(token not in wire for token in (b"GOLD_ANNOTATION", b"RETRIEVED_CACHE",
                                                       b"support_ordinals", b"NOVEL", b"exe_ans", b"program"))
            assert all(token not in key for token in (b"GOLD_ANNOTATION", b"exe_ans", b"program", b"author_id"))
        altered = deepcopy(train_rows)
        altered[0]["qa"]["gold_inds"] = {"missing": "EXCLUDED GOLD NOT ACCESSED BY PROJECTOR"}
        altered[6]["qa"].update(gold_inds={"table_2": "NEW_POSITIVE"}, exe_ans=67, program="add(3, 64)")
        after, after_counts = t.projected(core, dev, count, core.encode(altered), train_scope)
        assert after_counts == census
        retained_role = ledger[6]["assignment"]
        changed = {k for k in products if products[k] != after[k]}
        assert changed == {f"{retained_role}-support-key.jsonl"}

        reversed_rows = list(reversed(train_rows))
        opposite, census_reordered = t.projected(core, dev, count, core.encode(reversed_rows), train_scope)
        remapped = {row["author_id"]: row["assignment"]
                    for row in load_lines(opposite["owner-train-group-index.jsonl"])}
        assert remapped == {row["author_id"]: row["assignment"] for row in ledger}
        assert census_reordered == census

        altered[6]["qa"].update(gold_inds={"table_999": "INVALID"})
        stop(lambda: t.projected(core, dev, count, core.encode(altered), train_scope),
             "publisher-support-id-outside-inventory", (core.Stop,))
        stop(lambda: t.projected(core, dev, count, core.encode(train_rows[:-1]), train_scope),
             "full-development-denominator", (core.Stop,))
        stop(lambda: t.independent_author_id("malformed"), "result-author-id-shape")
        bad_projection = load_lines(products[f"{retained_role}-blind-wire.jsonl"])[0]
        bad_projection["candidates"][-1]["author_text"] = "GOLD_LEAK"
        stop(lambda: t.independent_fingerprints(bad_projection["question"], bad_projection["candidates"]),
             "candidate-reference-table-render")

        train_out = root / "recorded-train"
        with patch.object(t, "frozen_dev", return_value=(dev, count)), patch.object(
                t, "TRAIN", train_scope), patch.object(t, "load_parent", return_value=core):
            _, native_style = t.run(SimpleNamespace(dev_projection=owner_dev, train_input=train_input,
                                                     train_capture_sha256=capture, output=train_out))
        assert native_style["status"] == "train_roles_verified"
        assert native_style["frozen_dev_rewritten"] is False and native_style["frozen_dev_gold_opened"] is False
        assert native_style["census"] == census
        assert train_out.stat().st_mode & 0o777 == 0o700
        for name, data in products.items():
            member = train_out / "owner-private" / name
            assert member.stat().st_mode & 0o777 == 0o600
            assert member.read_bytes() == data and native_style["artifacts"][name] == t.digest(data)
        assert t.digest((owner_dev / "source.safe.json").read_bytes()) == dev_pin
        assert all(not any(r.values()) for r in census["residual_cross_role_keys_by_type"].values())
        bad_raw, bad_path, bad_scope = changed_input(core, root, altered)
        failed_out = root / "failed-train"
        with patch.object(t, "frozen_dev", return_value=(dev, count)), patch.object(
                t, "TRAIN", bad_scope), patch.object(t, "load_parent", return_value=core):
            _, stopped = t.run(SimpleNamespace(dev_projection=owner_dev, train_input=bad_path,
                                                 train_capture_sha256=t.digest(bad_raw), output=failed_out))
        assert stopped["status"] == "stopped_before_train_projection"
        assert stopped["private_wires_written"] is False
        assert {p.name for p in failed_out.iterdir()} == {"source.safe.json"}
    report = {"generated_only": True, "native_files_or_predictions_opened": False,
              "independent_graph_replay": True, "fit": role_items["fit"]["questions"],
              "tuning": role_items["tuning"]["questions"], "excluded": 6,
              "dev_rows": len(dev_rows), "train_rows": len(train_rows), "passed": True}
    print(core.encode(report).decode(), end="")


if __name__ == "__main__":
    main()
