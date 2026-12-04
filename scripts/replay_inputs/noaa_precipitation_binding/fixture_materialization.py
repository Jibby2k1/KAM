"""Generated packet, source assignment and owner/worker custody checks."""

from collections import Counter
from contextlib import redirect_stdout
from datetime import date
from io import StringIO
from itertools import product
import json
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import materialize_development as m
from qualify import digest
from qualify_development import aggregate_capacity, load_design, read_daily


def reject(function, phrase):
    try:
        function()
    except (ValueError, FileExistsError) as error:
        assert phrase in str(error), str(error)
    else:
        raise AssertionError("invalid source custody or renderer handoff was accepted")


def packets_fixture(root, cfg):
    directory = root / "packets"
    directory.mkdir(mode=0o700)
    expected = tuple(f"generated body {i:02}".encode() for i in range(1, 19))
    for index, packet in enumerate(expected, 1):
        m.write_private(directory / f"value-{index:02}.csv", packet)
    pins, total = [digest(body) for body in expected], sum(map(len, expected))
    assert m.exact_batches(directory, pins, total, cfg) == expected
    reject(lambda: m.exact_batches(directory, pins, total + 1, cfg), "byte count")
    last = directory / "value-18.csv"
    last.write_bytes(b"changed same-roster publisher response")
    reject(lambda: m.exact_batches(directory, pins, total, cfg), "slots 18")
    last.write_bytes(expected[-1])
    last.chmod(0o644)
    reject(lambda: m.exact_batches(directory, pins, total, cfg), "owner-only")
    last.chmod(0o600)
    (directory / "unexpected.csv").touch(mode=0o600)
    reject(lambda: m.exact_batches(directory, pins, total, cfg), "exactly")
    assert not (root / "output").exists()


def native_fixture(cfg):
    cfg = cfg | {
        "station_batch_size": 2, "minimum_station_usable_endpoint_dates": 2,
        "minimum_diagnostic_contexts": 1, "minimum_natural_noncheckerboard_fillers": 1,
        "minimum_distinct_blocks_per_lane": 1,
    }
    roster = [("1-1", "filler", "SYNTH-FAC-A"), ("1-1", "filler", "SYNTH-FAC-B"),
              ("1-2", "diagnostic", "SYNTH-FAC-C"), ("1-2", "diagnostic", "SYNTH-FAC-D")]
    days = [(date(2025, 1, 11), date(2025, 1, 25)), (date(2025, 2, 8), date(2025, 3, 11))]
    logical = (((0, 20), (0, 30)), ((0, 40), (50, 0)))
    data = [("STATION,DATE,PRCP,PRCP_ATTRIBUTES\n" +
             "".join(f'{roster[2*i+station][2]},{days[i][day]},{logical[i][day][station] / 10:.1f},",,W,"\n'
                     for day, station in product(range(2), repeat=2))).encode() for i in range(2)]
    values, counts = {}, Counter()
    for i, raw in enumerate(data):
        decoded, audit = read_daily(raw, [record[2] for record in roster[i*2:(i+1)*2]], cfg)
        values.update(decoded)
        counts.update(audit)
    capacity = aggregate_capacity(roster, values, cfg)
    safe = {"capacity": capacity, "value_source_counts": dict(counts),
            "station_value_batches_sha256_in_metadata_order": [digest(row) for row in data],
            "station_value_bytes_total": sum(map(len, data)), "ordered_roster_sha256": digest(m.encode(roster))}
    cases, decoded = m.decode_roster(roster, data, safe, cfg)
    assert (len(cases), capacity["checked_diagnostic_views"]) == (2, 4)
    assert Counter(context.lane for context in cases) == {"diagnostic": 1, "filler": 1}
    assert decoded == values
    reject(lambda: m.decode_roster(roster, data, safe | {"value_source_counts": {}}, cfg), "endpoint eligibility")
    reject(lambda: m.decode_roster(roster, data, safe | {"capacity": {}}, cfg), "context capacity")
    return cfg, safe, roster, cases, values


def handoff_fixture(root, native):
    cfg, _, roster, cases, values = native
    secret = bytes(range(32))
    lookup = {row[2]: i // 2 + 1 for i, row in enumerate(roster)}
    documents = m.handoff(cases, values, cfg, secret, lookup)
    assert documents == m.handoff(list(reversed(cases)), values, cfg, secret, lookup)
    assert m.assignment_commitment(cases) == m.assignment_commitment(list(reversed(cases)))
    assert m.handoff(cases, values, cfg, secret[::-1], lookup) != documents

    contexts = documents["worker/evidence.json"]["contexts"]
    requests = documents["worker/requests.json"]["requests"]
    grader = {row["view_id"]: row for row in documents["custody/grade_key.json"]["views"]}
    source = {row["observation_id"]: row for row in documents["custody/source_key.json"]["observations"]}
    assert len(contexts) == 2 and len(requests) == len(grader) == len(source) == 8
    by_context = {row["context_id"]: row["observations"] for row in contexts}
    assert all(set(context) == {"context_id", "observations"} for context in contexts)
    for request in requests:
        assert set(request) == {"view_id", "context_id", "scope"}
        target, = [item for item in by_context[request["context_id"]] if item["scope"] == request["scope"]]
        assert set(target) == {"observation_id", "scope", "amount_tenths"}
        truth = grader[request["view_id"]]
        assert truth["world"] == "observed" and truth["evidence_observation_id"] == target["observation_id"]
        assert (truth["answer_endpoint"] == "recorded_zero") == (target["amount_tenths"] == 0)
        owner = source[target["observation_id"]]
        assert values[owner["facility_family"]][date.fromisoformat(owner["publisher_date"])][0] == target["amount_tenths"]

    manifest = {"output_sha256": {path: digest(m.encode(data)) for path, data in documents.items()}}
    out = root / "output"
    m.publish_private(out, documents, manifest)
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert all(stat.S_IMODE((out / sub).stat().st_mode) == 0o700 for sub in ("worker", "custody"))
    for path, raw in manifest["output_sha256"].items():
        assert digest((out / path).read_bytes()) == raw and stat.S_IMODE((out / path).stat().st_mode) == 0o600
    assert (out / "custody/release.private.json").is_file()
    reject(lambda: m.publish_private(out, documents, manifest), "File exists")


def verify_only_fixture(native):
    args = ["materialize_development.py", "--metadata-packets", "generated-meta", "--value-responses",
            "generated-values", "--verify-only"]
    with patch.object(sys, "argv", args), patch.object(m, "exact_native_inputs", return_value=native):
        with patch.object(m, "handoff", side_effect=AssertionError("verify-only tried to create worker data")):
            captured = StringIO()
            with redirect_stdout(captured):
                m.main()
    note = json.loads(captured.getvalue())
    assert note["release_created"] is False and note["verified_response_packets"] == 2
    assert note["complete_contexts"] == 2 and note["individual_query_views"] == 8


if __name__ == "__main__":
    cfg, _, _, _ = load_design()
    native = native_fixture(cfg)
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        packets_fixture(root, cfg)
        handoff_fixture(root, native)
    verify_only_fixture(native)
    print("Generated 18-packet fail-closed, capacity parity, stable aliases, custody, and verify-only checks passed.")
