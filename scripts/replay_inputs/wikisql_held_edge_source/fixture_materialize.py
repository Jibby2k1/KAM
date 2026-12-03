"""Exercise held source replay, role separation and immutable output on invented data."""

from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest.mock import patch

import materialize_held as release
import qualify_held as frozen


def fixture_inputs(root):
    names = "Alpha Bravo Charlie Delta Echo Foxtrot Golf Hotel India Juliett Kilo Lima".split()
    tables, questions, families = {}, {}, {}
    with sqlite3.connect(root / "test.db") as native:
        for index in (1, 2):
            identifier = f"fixture_station_{index}"
            key = "test", identifier
            stem = "Red Line" if index == 1 else "Blue Line"
            rows = tuple((f"{stem} {name}", str(100 * index + i), "Passenger count") for i, name in enumerate(names))
            table = frozen.w.Table(identifier, str(1000 + index), f"Generated {stem}", ("Station", "Riders", "Unit"),
                                   ("text", "real", "text"), rows)
            target = 0 if index == 1 else len(rows) - 1
            question = f"How many riders used {stem} {names[target]}?"
            plan = (0, 1, ((0, 0, rows[target][0]),))
            tables[key] = table
            questions[key] = {frozen.w.text_key(question): [(question, plan)]}
            families[key] = [key]
            physical = frozen.w.safe_table_name(identifier)
            native.execute(f'CREATE TABLE "{physical}" (col0 text, col1 real, col2 text)')
            native.executemany(f'INSERT INTO "{physical}" VALUES (?, ?, ?)',
                               [(name.lower(), float(riders), unit.lower()) for name, riders, unit in rows])
    return tables, questions, families


def must_reject(fn, message):
    try:
        fn()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("an invalid generated handoff was accepted")


def check(tokenizer):
    key = bytes(range(32))
    with TemporaryDirectory(prefix="kam-generated-held-handoff-") as name:
        root = Path(name)
        tables, questions, families = fixture_inputs(root)
        with patch.object(frozen, "REQUIRED", 2):
            candidates, metrics, counts = release.accepted_candidates(root, tables, questions, families, tokenizer, key)
        assert len(candidates) == len(metrics) == counts["single_fact_candidates"] == 2
        assert counts["unreserved_test_components_inspected"] == 2
        assert len({candidate[1]["family"] for candidate in candidates}) == 2
        sheets = release.render_candidates(candidates, tokenizer, key)
        assert sheets == release.render_candidates(candidates, tokenizer, key)
        wire, geometry, orientation = sheets
        assert [item["id"] for item in wire["rows"]] != [candidate[0]["id"] for candidate in candidates]
        assert not set(wire["rows"][0]).intersection({"worlds", "expected", "role", "family"})
        assert [row["worlds"] for row in orientation["rows"]] == [candidate[1]["worlds"] for candidate in candidates]
        assert len(geometry["rows"][0]["evidence"]) == len(geometry["rows"][0]["background"])

        output = root / "approved"
        output.mkdir(mode=0o700)
        manifest_sha = release.atomic_release(output, sheets, release.CAPACITY_SHA256, expected=2)
        bundle = output / "handoff"
        assert {p.name for p in output.iterdir()} == {"handoff"}
        assert release.load_worker(bundle, manifest_sha, expected=2) == release.worker_cases(wire, geometry, expected=2)
        manifest = json.loads((bundle / release.MANIFEST).read_bytes())
        assert not manifest["model_executed"] and manifest["cases"] == 2
        assert set(manifest["files_sha256"]) == {release.WORKER_WIRE, release.WORKER_GEOMETRY, release.OWNER_ORIENTATION}
        (bundle / "owner").rename(root / "isolated-owner")
        release.load_worker(bundle, manifest_sha, expected=2)
        must_reject(lambda: release.atomic_release(output, sheets, release.CAPACITY_SHA256, expected=2), "empty owner")
        must_reject(lambda: release.load_worker(bundle, "0" * 64, expected=2), "Commitment mismatch")

        corrupt = deepcopy(sheets)
        corrupt[2]["rows"][0]["worlds"][0]["expected"] = [0, 0]
        rejected = root / "rejected"
        rejected.mkdir(mode=0o700)
        must_reject(lambda: release.atomic_release(rejected, corrupt, release.CAPACITY_SHA256, expected=2), "do not mirror")
        assert not any(rejected.iterdir())

        corrupt = deepcopy(wire)
        corrupt["rows"][0]["presentations"][0][1][1] = 5
        must_reject(lambda: release.worker_cases(corrupt, geometry, expected=2), "mirror geometry")
        worker_file = bundle / "worker" / release.WORKER_GEOMETRY
        with worker_file.open("ab") as handle:
            handle.write(b" ")
        must_reject(lambda: release.load_worker(bundle, manifest_sha, expected=2), "Commitment mismatch")

    # Authenticate the checked-in aggregate only. This fixture opens no publisher-test rows.
    release.admit_capacity(Path(__file__).with_name("capacity.safe.json"))
    print("Generated WikiSQL owner handoff verified")


if __name__ == "__main__":
    from tokenizers import Tokenizer

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    frozen.require_pin(args.tokenizer, frozen.TOKENIZER)
    check(Tokenizer.from_file(str(args.tokenizer)))
