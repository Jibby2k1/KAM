#!/usr/bin/env python3
"""Lossless bounded wire and retained-state frames for typed Debian revisions."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from string import ascii_letters, digits
from typing import NamedTuple, Optional


POLICY = "https://www.debian.org/doc/debian-policy/ch-controlfields.html#version"
MANPAGE = "https://manpages.debian.org/testing/dpkg-dev/deb-version.7.en.html"
PACKAGE_PATTERN = re.compile(rb"[a-z0-9][a-z0-9+.\-]+")
# Transport alphabet only. Source admission is responsible for Debian version grammar.
VERSION_PATTERN = re.compile(rb"[A-Za-z0-9.+~:\-]+")
CODENAMES = (b"sid", b"trixie")
FIXED_SCOPE = (b"main", b"amd64", b"Version")
SCHEMA_BYTES = b"".join(bytes((len(token),)) + token for token in (*CODENAMES, *FIXED_SCOPE))
OFFICIAL_EXAMPLES = (
    b"1.4-5", b"1.4-5+deb10u1", b"1.4-5+deb10u2", b"1.5-1~deb10u1", b"1.5-0+deb10u1",
    b"1.4", b"1.4+deb11u1", b"1.4-5+deb10u1~bpo9u1",
)


class Address(NamedTuple):
    package: bytes
    codename: bytes
    component: bytes = b"main"
    architecture: bytes = b"amd64"
    field: bytes = b"Version"


def canonical_bytes(data, pattern, limit, field):
    if not isinstance(data, bytes) or not pattern.fullmatch(data):
        raise ValueError(f"invalid {field} bytes")
    if len(data) > limit:
        raise ValueError(f"{field} exceeds {limit}-byte envelope")
    return data


def encode_span(data, bound, padded):
    tail = data.ljust(bound, b"\0") if padded else data
    return bytes((len(data),)) + tail


def decode_span(span, bound, padded):
    if not span or span[0] > bound:
        raise ValueError("invalid frame length")
    size = span[0]
    expected = bound if padded else size
    if len(span) != 1 + expected or any(span[1 + size :]):
        raise ValueError("wrong frame width or noncanonical padding")
    return span[1 : 1 + size]


@dataclass(frozen=True)
class Codec:
    package_bound: int = 96
    version_bound: int = 128

    def __post_init__(self):
        if not 2 <= self.package_bound <= 255 or not 1 <= self.version_bound <= 255:
            raise ValueError("a one-byte length must encode each bound")

    @property
    def key_bytes(self):
        return self.package_bound + 2

    @property
    def payload_bytes(self):
        return self.version_bound + 1

    @property
    def record_bytes(self):
        return self.key_bytes + self.payload_bytes

    def encode_key(self, address, *, padded=False):
        if address[2:] != FIXED_SCOPE or address.codename not in CODENAMES:
            raise ValueError("address outside sid/trixie main amd64 Version scope")
        tag = CODENAMES.index(address.codename) + 1
        package = canonical_bytes(address.package, PACKAGE_PATTERN, self.package_bound, "package")
        return bytes((tag,)) + encode_span(package, self.package_bound, padded)

    def decode_key(self, frame, *, padded=False):
        if not frame or not 1 <= frame[0] <= len(CODENAMES):
            raise ValueError("invalid codename tag")
        package = decode_span(frame[1:], self.package_bound, padded)
        canonical_bytes(package, PACKAGE_PATTERN, self.package_bound, "package")
        return Address(package, CODENAMES[frame[0] - 1], *FIXED_SCOPE)

    def encode_value(self, version: Optional[bytes], *, padded=False):
        value = b"" if version is None else canonical_bytes(version, VERSION_PATTERN, self.version_bound, "Version")
        return encode_span(value, self.version_bound, padded)

    def decode_value(self, frame, *, padded=False):
        value = decode_span(frame, self.version_bound, padded)
        return canonical_bytes(value, VERSION_PATTERN, self.version_bound, "Version") if value else None

    def encode_event(self, address, version):
        if version is None:
            raise ValueError("withholding is an absent observation")
        return self.encode_key(address) + self.encode_value(version)

    def decode_event(self, event):
        if len(event) < 2:
            raise ValueError("short event")
        split = 2 + event[1]
        address = self.decode_key(event[:split])
        version = self.decode_value(event[split:])
        if version is None:
            raise ValueError("an observed event must contain a Version")
        return address, version


class FixedStore:
    """A one-current-value-per-address store with a single retained bytearray."""

    def __init__(self, codec, capacity, snapshot=None):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.codec, self.capacity = codec, capacity
        target_size = codec.record_bytes * capacity
        if snapshot is not None and len(snapshot) != target_size:
            raise ValueError("wrong snapshot size")
        self.state = bytearray(target_size if snapshot is None else snapshot)
        if snapshot is not None:
            checked_keys = set()
            for offset in self.offsets():
                key, value = self.record(offset)
                if key is not None:
                    if key in checked_keys or value is None:
                        raise ValueError("vacant occupied value or duplicate address in snapshot")
                    checked_keys.add(key)

    def offsets(self):
        return range(0, len(self.state), self.codec.record_bytes)

    def key_span(self, offset):
        return bytes(self.state[offset : offset + self.codec.key_bytes])

    def record(self, offset):
        value_start = offset + self.codec.key_bytes
        if self.state[offset] == 0:
            if any(self.state[offset : offset + self.codec.record_bytes]):
                raise ValueError("dirty vacant row")
            return None, None
        return (
            self.codec.decode_key(self.key_span(offset), padded=True),
            self.codec.decode_value(bytes(self.state[value_start : offset + self.codec.record_bytes]), padded=True),
        )

    def locate(self, exact_key):
        for offset in self.offsets():
            if self.key_span(offset) == exact_key:
                return offset
        return None

    def write(self, event):
        address, version = self.codec.decode_event(event)
        key = self.codec.encode_key(address, padded=True)
        value = self.codec.encode_value(version, padded=True)
        previous = self.locate(key)
        if previous is None:
            offset = next((slot for slot in self.offsets() if self.state[slot] == 0), None)
            if offset is None:
                raise ValueError("capacity exhausted")
            data = key + value
        else:
            offset = previous + self.codec.key_bytes
            data = value
        changed = sum(a != b for a, b in zip(data, self.state[offset : offset + len(data)]))
        self.state[offset : offset + len(data)] = data
        return {"touched_bytes": len(data), "changed_bytes": changed}

    def read(self, address):
        slot = self.locate(self.codec.encode_key(address, padded=True))
        return None if slot is None else self.record(slot)[1]

    def accounting(self):
        occupied = [self.record(offset) for offset in self.offsets() if self.state[offset]]
        key_used = sum(2 + len(key.package) for key, _ in occupied)
        value_used = sum(1 + len(value) for _, value in occupied)
        occupied_capacity = self.codec.record_bytes * len(occupied)
        return {
            "rows_allocated": self.capacity,
            "rows_occupied": len(occupied),
            "row_bytes": self.codec.record_bytes,
            "key_bytes_in_use": key_used,
            "value_bytes_in_use": value_used,
            "zero_padding_bytes_in_occupied_rows": occupied_capacity - key_used - value_used,
            "vacant_bytes": len(self.state) - occupied_capacity,
            "retained_dynamic_bytes": len(self.state),
            "retained_dynamic_bits": 8 * len(self.state),
            "fitted_dictionary_bytes": 0,
            "common_static_schema_bytes_in_wire_form": len(SCHEMA_BYTES),
        }


def rejects(function):
    try:
        function()
    except ValueError:
        return
    raise AssertionError("invalid input did not fail closed")


def check(codec):
    rng = Random(181771)
    addresses = []
    versions = list(OFFICIAL_EXAMPLES) + [b"0:1.0-0", b"1.0", b"2:4.5+git10~rc1-1+b2", b"2:4.5+GIT10~rc1-1+b2"]
    for index in range(1024):
        prefix = f"pkg{index:x}"
        length = rng.randrange(len(prefix), codec.package_bound + 1)
        token = prefix + "".join(rng.choices("a1+-.z", k=length - len(prefix)))
        addresses.append(Address(token.encode(), CODENAMES[index % 2]))
        length = rng.randrange(1, codec.version_bound + 1)
        versions.append(("1" + "".join(rng.choices(ascii_letters + digits + ".+~", k=length - 1))).encode())
    addresses.append(Address(b"a" * codec.package_bound, b"sid"))
    addresses.append(Address(b"a" * codec.package_bound, b"trixie"))
    versions.extend((b"1" * codec.version_bound, None))

    for padded in (False, True):
        key_frames = {codec.encode_key(key, padded=padded): key for key in addresses}
        value_frames = {codec.encode_value(value, padded=padded): value for value in versions}
        assert len(key_frames) == len(set(addresses)) and len(value_frames) == len(set(versions))
        assert all(codec.decode_key(frame, padded=padded) == key for frame, key in key_frames.items())
        assert all(codec.decode_value(frame, padded=padded) == value for frame, value in value_frames.items())
        if padded:
            assert {len(frame) for frame in key_frames} == {codec.key_bytes}
            assert {len(frame) for frame in value_frames} == {codec.payload_bytes}

    assert codec.encode_value(b"0:1.0-0") != codec.encode_value(b"1.0")
    assert codec.encode_value(versions[10]) != codec.encode_value(versions[11])
    key = addresses[0]
    invalid = [
        lambda: codec.encode_key(Address(b"a" * (codec.package_bound + 1), b"sid")),
        lambda: codec.encode_key(Address(b"a", b"sid")),
        lambda: codec.encode_key(Address(b"+aa", b"sid")),
        lambda: codec.encode_key(Address(b"aB", b"sid")),
        lambda: codec.encode_key(key._replace(architecture=b"arm64")),
        lambda: codec.encode_key(key._replace(codename=b"bookworm")),
        lambda: codec.encode_value(b"1" * (codec.version_bound + 1)),
        lambda: codec.encode_value(b""),
        lambda: codec.encode_value(b"1.2\0+1"),
        lambda: codec.encode_value(b"1.2 +1"),
        lambda: codec.encode_value("1.0–1".encode()),
        lambda: codec.decode_key(b"\0" + codec.encode_key(key)[1:]),
        lambda: codec.decode_key(codec.encode_key(key) + b"\0"),
        lambda: codec.decode_value(bytes((codec.version_bound + 1,)) + b"1"),
        lambda: codec.decode_value(b"\0\x01" + bytes(codec.version_bound - 1), padded=True),
        lambda: codec.decode_value(b"\x02" + b"1"),
        lambda: codec.decode_event(codec.encode_key(key) + b"\0"),
    ]
    for invalid_case in invalid:
        rejects(invalid_case)

    bank = FixedStore(codec, 40)
    fixture_pairs = [(key, version) for key, version in zip(addresses, versions)]
    assert all(codec.decode_event(codec.encode_event(key, value)) == (key, value) for key, value in fixture_pairs)
    writes = [bank.write(codec.encode_event(key, value)) for key, value in fixture_pairs[:35]]
    stored = bank.accounting()
    assert writes and all(item["touched_bytes"] == codec.record_bytes for item in writes)
    assert stored["rows_occupied"] == 35
    assert stored["key_bytes_in_use"] + stored["value_bytes_in_use"] + stored["zero_padding_bytes_in_occupied_rows"] + stored["vacant_bytes"] == stored["retained_dynamic_bytes"]
    snapshot = bytes(bank.state)
    writer_state = FixedStore(codec, 40, snapshot)
    assert all(writer_state.read(key) == value for key, value in fixture_pairs[:35])
    assert writer_state.read(addresses[35]) is None
    writer_state.write(codec.encode_event(key, b"1" * codec.version_bound))
    shortened = writer_state.write(codec.encode_event(key, b"2"))
    assert shortened == {"touched_bytes": codec.payload_bytes, "changed_bytes": codec.version_bound + 1}
    assert writer_state.read(key) == b"2"
    offset = writer_state.locate(codec.encode_key(key, padded=True))
    value_start = offset + codec.key_bytes
    assert bytes(writer_state.state[value_start : offset + codec.record_bytes]) == codec.encode_value(b"2", padded=True)
    prior = bytes(writer_state.state)
    rejects(lambda: writer_state.write(codec.encode_key(key) + bytes((codec.version_bound + 1,))))
    assert prior == bytes(writer_state.state)
    for next_key, version in fixture_pairs[35:40]:
        writer_state.write(codec.encode_event(next_key, version))
    full = bytes(writer_state.state)
    rejects(lambda: writer_state.write(codec.encode_event(addresses[40], b"1.0")))
    assert bytes(writer_state.state) == full
    malformed = bytearray(snapshot)
    malformed[-1] = 1
    rejects(lambda: FixedStore(codec, 40, malformed))
    return {
        "address_roundtrips_per_layout": len(addresses),
        "version_roundtrips_per_layout": len(versions),
        "event_roundtrips": len(fixture_pairs),
        "official_format_examples": len(OFFICIAL_EXAMPLES),
        "direct_invalid_cases": len(invalid),
        "failed_overflow_and_replay_left_state_unchanged": True,
        "long_to_short_cleared_stale_bytes": True,
        "accounting_for_35_generated_rows_in_40_slots": stored,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    codec = Codec()
    receipt = {
        "protocol": "kam-bounded-debian-revision-codec-v1",
        "scope": "Generated strings and official format examples only. Caps illustrative and require development lock.",
        "inputs": [POLICY, MANPAGE],
        "codec": {"package_bound": codec.package_bound, "version_bound": codec.version_bound},
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "tests": check(codec),
    }
    with args.output.open("x") as output:
        output.write(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
