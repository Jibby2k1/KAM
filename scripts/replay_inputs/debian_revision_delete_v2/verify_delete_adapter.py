#!/usr/bin/env python3
"""Test an exact 132-event typed revision envelope and adversarial mixed writes."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import debian_revision_codec as base
import delete_adapter as adapter
from delete_adapter import Delete, DeleteEnabledStore, ObservationCodec, Opcode, Put


PROTOCOL = "kam-bounded-revision-delete-adapter-v1"


def digest(data):
    return sha256(data).hexdigest()


def state_bytes(store):
    return bytes(store.state)


def address(number, *, alternate=False):
    return base.Address(f"pkg{number:03d}".encode(), b"trixie" if alternate else b"sid")


def count_occupied(store):
    return sum(tag != 0 for tag in store.state[::store.codec.record_bytes])


def check_readout(store, oracle):
    actual = {key: value for offset in store.offsets() for key, value in [store.record(offset)] if key is not None}
    assert actual == oracle and count_occupied(store) == len(oracle)


def must_reject_unchanged(store, frame, *, padded):
    saved = state_bytes(store)
    try:
        store.write(frame, padded=padded)
    except ValueError:
        assert saved == state_bytes(store)
        return
    raise AssertionError("invalid write was admitted")


def replay_deck(codec):
    target, alternate, sham = address(0), address(0, alternate=True), address(1)
    old = b"1" + b".a" * (codec.codec.version_bound // 2 - 1) + b"~"
    assert len(old) == codec.codec.version_bound
    new = b"2:1.3+git1~rc1-1"
    prefix = [Put(target, old), Put(alternate, b"1.0-1"), Put(sham, b"2.0-1")]
    prefix.extend(Put(address(i), b"1.0-1") for i in range(2, 98))
    suffix = [Put(address(i), b"1.0-1") for i in range(98, 130)]
    variants = {
        "before": Put(target, old),
        "revised": Put(target, new),
        "genuine_sham": Put(sham, b"2.0-2"),
        "no_op": Put(alternate, b"1.0-1"),
        "withheld": Delete(target),
    }
    assert len(prefix) == 99 and len(suffix) == 32
    common = {"prefix_sha256": digest(b"".join(codec.encode(event, padded=True) for event in prefix)),
              "suffix_sha256": digest(b"".join(codec.encode(event, padded=True) for event in suffix))}
    query_wire = codec.codec.encode_key(target)
    results = {}
    n_parity = 0
    n_base = 0
    for label, operation in variants.items():
        stream = [*prefix, operation, *suffix]
        raw_store, padded_store = [DeleteEnabledStore(codec, 131) for _ in range(2)]
        oracle = {}
        base_store = base.FixedStore(codec.codec, 131) if label != "withheld" else None
        bytes_written, bytes_changed = 0, 0
        peak_rows = 0
        stream_bytes = bytearray()
        intermediate = {}
        for step, event in enumerate(stream):
            raw, padded = [codec.encode(event, padded=flag) for flag in (False, True)]
            stream_bytes.extend(padded)
            assert codec.decode(raw) == codec.decode(padded, padded=True) == event
            before = state_bytes(raw_store)
            target_offset = raw_store.locate(raw_store.codec.encode_key(event.address, padded=True))
            a = raw_store.write(raw)
            b = padded_store.write(padded, padded=True)
            after = state_bytes(raw_store)
            assert a == b and after == state_bytes(padded_store)
            assert sum(i != j for i, j in zip(before, after)) == a.changed_bytes <= a.touched_bytes <= raw_store.codec.record_bytes
            n_parity += 1
            if isinstance(event, Put):
                oracle[event.address] = event.version
                if base_store is not None:
                    assert base_store.write(raw[1:]) == {"touched_bytes": a.touched_bytes, "changed_bytes": a.changed_bytes}
                    assert state_bytes(base_store) == after
                    n_base += 1
            else:
                assert a.operation is Opcode.DELETE and target_offset is not None
                del oracle[event.address]
                end = target_offset + raw_store.codec.record_bytes
                assert not any(after[target_offset:end])
                assert before[:target_offset] == after[:target_offset] and before[end:] == after[end:]
                assert raw_store.read(target) is None and raw_store.read(alternate) == b"1.0-1"
                assert DeleteEnabledStore(codec, 131, after).read(target) is None
                assert a.touched_bytes == raw_store.codec.record_bytes
            if step == len(prefix):
                intermediate = {"before_sha256": digest(before), "after_sha256": digest(after),
                                "changed_bytes": a.changed_bytes, "touched_bytes": a.touched_bytes,
                                "occupied": count_occupied(raw_store)}
            check_readout(raw_store, oracle)
            peak_rows = max(peak_rows, len(oracle))
            bytes_written += a.touched_bytes
            bytes_changed += a.changed_bytes

        assert len(stream_bytes) == 132 * codec.padded_bytes
        final = state_bytes(raw_store)
        restored = DeleteEnabledStore(codec, 131, final)
        check_readout(restored, oracle)
        expected = new if label == "revised" else None if label == "withheld" else old
        assert restored.read(codec.codec.decode_key(query_wire)) == expected
        assert peak_rows == (130 if label == "withheld" else 131)
        results[label] = {"final_state_sha256": digest(final), "peak_rows": peak_rows,
                          "wire_sha256": digest(stream_bytes), "exact_expected_read": True,
                          "variant_step": intermediate, "touched_bytes_all_events": bytes_written,
                          "changed_bytes_all_events": bytes_changed}

        reduced = DeleteEnabledStore(codec, 130)
        for event in stream if label == "withheld" else stream[:-1]:
            reduced.write(codec.encode(event, padded=True), padded=True)
        assert count_occupied(reduced) == 130
        if label != "withheld":
            must_reject_unchanged(reduced, codec.encode(stream[-1], padded=True), padded=True)
        results[label]["capacity_130_result"] = "fits" if label == "withheld" else "atomic_last_event_rejection"

    assert results["before"]["final_state_sha256"] == results["no_op"]["final_state_sha256"]
    assert len({item["variant_step"]["before_sha256"] for item in results.values()}) == 1
    return {"views": results, "padded_raw_state_parity_events": n_parity, "put_only_state_parity_events": n_base,
            "events_per_view": 132, "common_fixture_digests": common, "query_sha256": digest(query_wire)}


def edge_cases(codec):
    target, alternate, fresh = address(0), address(0, alternate=True), address(2)
    bank = DeleteEnabledStore(codec, 2)
    max_name = base.Address(b"a" * codec.codec.package_bound, b"sid")
    max_version = b"1" * codec.codec.version_bound
    largest_put = codec.encode(Put(max_name, max_version))
    largest_delete = codec.encode(Delete(max_name))
    assert len(largest_put) == codec.maximum_wire_bytes == 228 and len(largest_delete) == 99
    assert codec.decode(largest_put) == Put(max_name, max_version)
    assert codec.decode(largest_delete) == Delete(max_name)
    bank.write(codec.encode(Put(target, max_version)))
    bank.write(codec.encode(Put(alternate, b"2.1-2+Deb1")))
    full = state_bytes(bank)

    assert bank.write(codec.encode(Delete(fresh))) == adapter.WriteReceipt(Opcode.DELETE, 0, 0)
    assert state_bytes(bank) == full
    must_reject_unchanged(bank, codec.encode(Put(fresh, b"3.0-1")), padded=False)
    must_reject_unchanged(bank, codec.encode(Put(fresh, b"3.0-1"), padded=True), padded=True)

    good_delete = codec.encode(Delete(target))
    padded_delete = codec.encode(Delete(target), padded=True)
    good_put = codec.encode(Put(target, b"1.3-1"))
    version_index = 3 + good_put[2]
    bad = [
        (b"", False), (bytearray(good_delete), False), (b"\0" + good_delete[1:], False),
        (b"\x03" + good_delete[1:], False), (good_delete[:1] + b"\0" + good_delete[2:], False),
        (good_delete[:2] + b"\xff" + good_delete[3:], False), (good_delete[:-1], False),
        (good_delete + b"\0", False), (good_delete + b"\x01a", False),
        (padded_delete[:-1] + b"\x01", True), (padded_delete[:-1], True),
        (good_delete[:3] + b"\x00" + good_delete[4:], False), (good_put[:version_index], False),
        (good_put[:version_index] + b"\0", False),
        (good_put[:version_index] + b"\xff" + good_put[version_index + 1:], False),
        (good_put[:-1], False), (good_put + b"\0", False),
        (good_put[:version_index + 1] + b" " + good_put[version_index + 2:], False),
        (codec.encode(Put(target, b"1.3-1"), padded=True)[:-1] + b"\x01", True),
    ]
    for frame, padded in bad:
        must_reject_unchanged(bank, frame, padded=padded)
    assert state_bytes(bank) == full

    deleted = bank.write(good_delete)
    deleted_state = state_bytes(bank)
    slot = codec.codec.record_bytes
    assert deleted == adapter.WriteReceipt(Opcode.DELETE, slot, sum(x != 0 for x in full[:slot]))
    assert deleted_state[:slot] == bytes(slot) and deleted_state[slot:] == full[slot:]
    assert bank.read(target) is None and bank.read(alternate) == b"2.1-2+Deb1"
    repeated = bank.write(padded_delete, padded=True)
    assert repeated == adapter.WriteReceipt(Opcode.DELETE, 0, 0) and state_bytes(bank) == deleted_state
    bank.write(codec.encode(Put(fresh, b"9.0~rc1")))
    assert bank.locate(codec.codec.encode_key(fresh, padded=True)) == 0
    assert bank.read(fresh) == b"9.0~rc1" and bank.read(target) is None
    return {"maximum_put_wire_bytes": len(largest_put), "maximum_delete_wire_bytes": len(largest_delete),
            "malformed_trials_rejected_atomically": len(bad), "full_store_put_failures_unchanged": 2,
            "absent_delete_unchanged": True, "target_row_zeroed": True, "repeated_delete_unchanged": True,
            "cleared_row_reused": True, "unrelated_same_package_codename_preserved": True,
            "full_state_sha256": digest(full), "state_after_delete_sha256": digest(deleted_state)}


def generated_mixed_write_check(codec):
    rng = Random(181873)
    capacity = 11
    keys = tuple(address(i, alternate=i % 4 == 0) for i in range(27))
    store = DeleteEnabledStore(codec, capacity)
    oracle = {}
    counts = Counter()
    for tick in range(1024):
        key = rng.choice(keys)
        padded = tick % 2 == 0
        before = state_bytes(store)
        if rng.random() < .34:
            result = store.write(codec.encode(Delete(key), padded=padded), padded=padded)
            present = key in oracle
            oracle.pop(key, None)
            if not present:
                assert state_bytes(store) == before and result == adapter.WriteReceipt(Opcode.DELETE, 0, 0)
            counts["deleted_present" if present else "deleted_absent"] += 1
        else:
            version = f"{rng.randint(1, 100)}:3.0~test{tick}-2+b1".encode()
            frame = codec.encode(Put(key, version), padded=padded)
            if key not in oracle and len(oracle) == capacity:
                must_reject_unchanged(store, frame, padded=padded)
                counts["full_capacity_rejection"] += 1
            else:
                counts["put_existing" if key in oracle else "put_new"] += 1
                store.write(frame, padded=padded)
                oracle[key] = version
        check_readout(store, oracle)
        restored = DeleteEnabledStore(codec, capacity, state_bytes(store))
        check_readout(restored, oracle)
        assert all(restored.read(key) == oracle.get(key) for key in keys)
    assert len(counts) == 5 and sum(counts.values()) == 1024
    return {"disjoint_fixture_steps": dict(counts), "final_state_sha256": digest(state_bytes(store))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("fixture requires assertions")
    codec = ObservationCodec()
    summary = {
        "protocol": PROTOCOL,
        "sources_sha256": {"v1": adapter.BASE_SHA256, "adapter": digest(Path(adapter.__file__).read_bytes()),
                            "checker": digest(Path(__file__).read_bytes())},
        "storage": {"retained_row_bytes": codec.codec.record_bytes, "slots": 131,
                    "retained_state_bytes": 131 * codec.codec.record_bytes,
                    "retained_state_bits": 131 * codec.codec.record_bytes * 8,
                    "writer_event_padded_width": codec.padded_bytes},
        "five_view_deck": replay_deck(codec), "edge_cases": edge_cases(codec),
        "mixed_write_fixture": generated_mixed_write_check(codec),
        "scope": "Deterministic generated inputs and exact state-byte checks. The adapter holds one latest value per typed key.",
    }
    with args.output.open("x") as out:
        out.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
