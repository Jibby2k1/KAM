"""Validate the bounded binary codec against the frozen fit/development transcripts."""
from collections import Counter
from hashlib import sha256, file_digest
from itertools import zip_longest
from pathlib import Path
import gzip
import json
import sys

import debian_revision_codec as v1
from delete_adapter import Delete, DeleteEnabledStore, ObservationCodec, Put

PUBLIC_RECEIPT_SHA = "551ca513c427cbd4a915f099329cceaf2dde70b4c32dff802337daead5ba921b"
REPO = Path(__file__).resolve().parents[3]
PUBLIC_RECEIPT = REPO / "results/general_benchmarks_evidence_loss/ld-debian-snapshot-fit-development-materialization.json"
EXPECTED_CASES = {"fit": 558, "development": 928}
VIEWS = ("previous", "current", "sham", "no_op", "withheld")
CAPACITY = 131


def address(fields):
    assert fields[2:] == ["main", "amd64", "Version"]
    return v1.Address(*(field.encode("ascii") for field in fields))


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def encode_cohort(root, phase, manifest, codec):
    paths = {role: root / f"{phase}-{role}.jsonl.gz" for role in ("inputs", "oracles")}
    for role, location in paths.items():
        expected = manifest[f"{phase}_{role}"]
        with gzip.open(location, "rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == expected["canonical_jsonl_sha256"]
        assert expected["records"] == EXPECTED_CASES[phase]
    encoded_stream = sha256()
    cases, max_key, max_version, max_wire = 0, 0, 0, 0
    counts, changes = Counter(), Counter()

    def event_frame(event):
        nonlocal max_key, max_version, max_wire
        raw = codec.encode(event)
        padded = codec.encode(event, padded=True)
        assert codec.decode(raw) == codec.decode(padded, padded=True) == event
        max_key = max(max_key, len(event.address.package))
        if isinstance(event, Put):
            max_version = max(max_version, len(event.version))
        max_wire = max(max_wire, len(raw))
        return padded

    with gzip.open(paths["inputs"], "rt", encoding="ascii") as stream, \
            gzip.open(paths["oracles"], "rt", encoding="ascii") as labels:
        for record, target in zip_longest(stream, labels):
            assert record and target
            row, oracle = json.loads(record), json.loads(target)
            assert row["case_id"] == oracle["case_id"]
            query = address(row["common_query"])
            wire_key = codec.codec.encode_key(query, padded=True)
            wire_query = (bytes((3,)) + wire_key).ljust(codec.padded_bytes, b"\0")
            assert len(wire_query) == codec.padded_bytes and wire_query[0] == 3
            assert codec.codec.decode_key(wire_query[1:1 + len(wire_key)], padded=True) == query
            assert not any(wire_query[1 + len(wire_key):])
            prefill = [Put(address(key), value.encode("ascii")) for key, value in row["common_prefill"]]
            suffix = [Put(address(key), value.encode("ascii")) for key, value in row["common_suffix"]]
            assert len(prefill) == 99 and len(suffix) == 32
            assert len({event.address for event in prefill + suffix}) == 131
            initial = {event.address: event.version for event in prefill}
            assert query in initial and all(event.address != query for event in suffix)
            prefix_store = DeleteEnabledStore(codec, CAPACITY)
            prefill_frames = [event_frame(put) for put in prefill]
            for frame in prefill_frames:
                prefix_store.write(frame, padded=True)
            suffix_frames = [event_frame(put) for put in suffix]
            previous_snapshot = bytes(prefix_store.state)
            for view in VIEWS:
                op, key, value = row["view_intervention"][view]
                edited = address(key)
                expected = dict(initial)
                assert edited in expected
                expect_withheld = view == "withheld"
                if expect_withheld:
                    assert op == "delete" and value is None and edited == query
                    event = Delete(edited)
                    del expected[edited]
                else:
                    assert op == "put" and isinstance(value, str)
                    event = Put(edited, value.encode("ascii"))
                    expected[edited] = event.version
                store = DeleteEnabledStore(codec, CAPACITY, previous_snapshot)
                edit_frame = event_frame(event)
                encoded_stream.update(b"".join((*prefill_frames, edit_frame, *suffix_frames, wire_query)))
                edit = store.write(edit_frame, padded=True)
                post_edit_state = DeleteEnabledStore(codec, CAPACITY, bytes(store.state))
                assert post_edit_state.read(edited) == expected.get(edited)
                changes[f"{view}_max_touched_bytes"] = max(changes[f"{view}_max_touched_bytes"], edit.touched_bytes)
                changes[f"{view}_max_changed_bytes"] = max(changes[f"{view}_max_changed_bytes"], edit.changed_bytes)
                for frame in suffix_frames:
                    store.write(frame, padded=True)
                expected.update((put.address, put.version) for put in suffix)
                rows = [store.record(offset) for offset in store.offsets()]
                occupied = [(key, value) for key, value in rows if key is not None]
                assert len(occupied) == (130 if expect_withheld else 131)
                assert dict(occupied) == expected
                answer = store.read(query)
                assert (answer.decode("ascii") if answer is not None else None) == oracle["target"][view]
                counts[view] += 1
            cases += 1
    assert cases == EXPECTED_CASES[phase]
    assert set(counts.values()) == {cases}
    return {"cases": cases, "views_checked": sum(counts.values()), "view_counts": dict(counts),
            "all_retained_rows_match_independent_typed_map": True,
            "encoded_event_and_query_stream_sha256": encoded_stream.hexdigest(),
            "maximum_package_bytes": max_key, "maximum_version_bytes": max_version,
            "maximum_actual_wire_bytes_unpadded": max_wire, "intervention_bytes": dict(changes)}


def main(root, output):
    if not __debug__:
        raise RuntimeError("replay requires assertions")
    if output.exists():
        raise FileExistsError(output)
    assert digest(PUBLIC_RECEIPT) == PUBLIC_RECEIPT_SHA
    source = json.loads(PUBLIC_RECEIPT.read_bytes())["serialized_stream_commitments"]
    codec = ObservationCodec(v1.Codec(package_bound=96, version_bound=128))
    cohorts = {phase: encode_cohort(root, phase, source, codec) for phase in EXPECTED_CASES}
    summary = {"protocol": "kam-debian-revision-codec-fit-dev-audit-v1",
               "scope": "Lossless binary codec and exact-state validation on fit/development transcripts. No trained model or evaluation transcript examined.",
               "envelopes": {"package_bytes": 96, "version_bytes": 128, "observation_bytes": 256,
                             "maximum_occupied_rows": CAPACITY, "retained_bytes": CAPACITY * codec.codec.record_bytes},
               "public_materialization_and_canonical_stream_manifest_sha256": PUBLIC_RECEIPT_SHA,
               "runner_sha256": digest(Path(__file__)), "put_codec_sha256": digest(Path(v1.__file__)),
               "adapter_sha256": digest(Path(sys.modules["delete_adapter"].__file__)), "cohorts": cohorts}
    with output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print({phase: row["views_checked"] for phase, row in cohorts.items()})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
