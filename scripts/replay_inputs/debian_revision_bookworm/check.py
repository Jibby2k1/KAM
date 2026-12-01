"""Validate exact old snapshots and new typed codename isolation."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from bookworm_codec import BOOKWORM, SCHEMA_BYTES, BookwormCodec
import debian_revision_codec as base
from delete_adapter import Delete, DeleteEnabledStore, ObservationCodec, Put


def check(output):
    legacy = base.Codec()
    extended = BookwormCodec()
    assert legacy.record_bytes == extended.record_bytes == 227
    old_writer, new_writer = ObservationCodec(legacy), ObservationCodec(extended)
    encodings = 0
    for name in [f"pkg-extension-{i:04}".encode() for i in range(128)] + [b"p" * 96]:
        for padded in (False, True):
            enc = []
            for codename in (*base.CODENAMES, BOOKWORM):
                address = base.Address(name, codename)
                encoded = extended.encode_key(address, padded=padded)
                assert extended.decode_key(encoded, padded=padded) == address
                if codename != BOOKWORM:
                    assert encoded == legacy.encode_key(address, padded=padded)
                    encodings += 1
                enc.append(encoded)
            assert len(set(enc)) == 3

    old = DeleteEnabledStore(old_writer, 131)
    cases = [base.Address(f"pkg-era-{i:04}".encode(), code)
             for i in range(63) for code in base.CODENAMES]
    for i, key in enumerate(cases):
        old.write(old_writer.encode(Put(key, f"1.{i}-1".encode()), padded=True), padded=True)
    upgraded = DeleteEnabledStore(new_writer, 131, bytes(old.state))
    assert upgraded.state == old.state
    assert all(upgraded.read(old_key) == old.read(old_key) for old_key in cases)

    focal = base.Address(cases[0].package, BOOKWORM)
    put = new_writer.encode(Put(focal, b"1.23+deb12u1"), padded=True)
    upgraded.write(put, padded=True)
    assert upgraded.read(focal) == b"1.23+deb12u1"
    assert all(upgraded.read(old_key) == old.read(old_key) for old_key in cases)
    event = new_writer.encode(Delete(focal), padded=True)
    upgraded.write(event, padded=True)
    assert upgraded.read(focal) is None and upgraded.state == old.state

    before = bytes(upgraded.state)
    for tag in (0, 4, 255):
        malformed = bytes((put[0], tag)) + put[2:]
        try:
            upgraded.write(malformed, padded=True)
        except ValueError:
            assert upgraded.state == before
        else:
            raise ValueError("unexpected admission of an unassigned tag")
    receipt = {"protocol": "kam-bookworm-codec-extension-generated-v1", "same_legacy_encodings": encodings,
               "legacy_snapshot_values_preserved": len(cases), "bad_tag_atomic_rejections": 3,
               "legacy_free_row_restored_after_delete": True, "retained_store_bytes": len(before),
               "schema_bytes_before": len(base.SCHEMA_BYTES), "schema_bytes_after": len(SCHEMA_BYTES),
               "adapter_source_sha256": sha256(Path(sys.modules["bookworm_codec"].__file__).read_bytes()).hexdigest()}
    with output.open("x", encoding="ascii") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(receipt["same_legacy_encodings"], "old encodings and", len(cases), "restored values")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
