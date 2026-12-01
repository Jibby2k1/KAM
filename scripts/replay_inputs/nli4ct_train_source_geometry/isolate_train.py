#!/usr/bin/env python3
"""Isolate the one locked training annotation file by exact HTTP ZIP ranges."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import struct
import urllib.error
import urllib.request
import zlib


BASE = Path(__file__).resolve().parent
EOCD = struct.Struct("<4s4H2LH")
CENTRAL = struct.Struct("<4s6H3I5H2I")
LOCAL = struct.Struct("<4s5H3I2H")


class GateError(RuntimeError):
    """A source condition cannot safely be satisfied."""


def require(condition, reason):
    if not condition:
        raise GateError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ExactRanges:
    def __init__(self, url, archive_cap):
        self.url = url
        self.cap = archive_cap
        self.total = None
        self.etag = None
        self.events = []
        self.opener = urllib.request.build_opener(NoRedirect)

    def get(self, label, size, start=None):
        requested = f"bytes=-{size}" if start is None else f"bytes={start}-{start+size-1}"
        event = {"purpose": label, "range": requested, "requested_bytes": size, "accepted_bytes": 0}
        self.events.append(event)
        request = urllib.request.Request(
            self.url,
            headers={"Range": requested, "Accept-Encoding": "identity", "User-Agent": "KAM-source-exact-range/1"},
        )
        try:
            response = self.opener.open(request, timeout=12)
        except urllib.error.HTTPError as exc:
            event["http_status"] = exc.code
            event["declared_content_length"] = exc.headers.get("Content-Length")
            exc.close()
            raise GateError("publisher returned an HTTP error before range acceptance") from None
        except (urllib.error.URLError, TimeoutError):
            raise GateError("publisher connection closed or timed out before range acceptance") from None
        with response:
            event["http_status"] = response.status
            event["declared_content_length"] = response.headers.get("Content-Length")
            require(response.status == 206, "publisher did not return HTTP 206; body was left unread")
            require(response.geturl() == self.url, "unexpected URL")
            require(response.headers.get("Content-Encoding", "identity").lower() == "identity", "encoded response")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            require(match is not None, "missing strict Content-Range")
            left, right, total = map(int, match.groups())
            expected_left = total - size if start is None else start
            require(total <= self.cap and 0 <= expected_left <= right < total, "invalid archive bounds")
            require((left, right) == (expected_left, expected_left + size - 1), "wrong window in Content-Range")
            header_len = response.headers.get("Content-Length")
            require(header_len is None or header_len == str(size), "unexpected content length")
            etag = response.headers.get("ETag")
            if self.total is not None:
                require(total == self.total, "archive size changed")
                require(etag == self.etag, "publisher entity tag changed")
            self.total, self.etag = total, etag
            body = response.read(size + 1)
            require(len(body) == size, "wrong received range length")
            event.update(accepted_bytes=size, range_sha256=digest(body))
            return body


def zip_members(raw, count):
    offset = 0
    members = []
    for _ in range(count):
        require(len(raw) >= offset + CENTRAL.size, "truncated central entry")
        fields = CENTRAL.unpack_from(raw, offset)
        (magic, _, _, flags, method, _, _, crc, packed, unpacked,
         name_len, extra_len, comment_len, disk, _, _, member_offset) = fields
        require(magic == b"PK\x01\x02" and disk == 0, "invalid central entry")
        name_start = offset + CENTRAL.size
        name_end = name_start + name_len
        offset = name_end + extra_len + comment_len
        require(offset <= len(raw) and name_len > 0, "invalid central names")
        name = raw[name_start:name_end]
        try:
            path = PurePosixPath(name.decode("utf-8" if flags & 2048 else "cp437"))
        except UnicodeError:
            raise GateError("unsupported central name encoding") from None
        require(not path.is_absolute() and ".." not in path.parts and b"\x00" not in name, "unsafe central path")
        members.append((path, name, flags, method, crc, packed, unpacked, member_offset))
    require(offset == len(raw), "unexplained bytes in central directory")
    return members


def index_archive(remote, caps, receipt, expected_size=None):
    footer_start = None if expected_size is None else expected_size - EOCD.size
    footer = remote.get("ZIP footer", EOCD.size, footer_start)
    require(expected_size is None or expected_size == remote.total, "pinned HEAD size conflicts")
    magic, disk, index_disk, disk_count, count, index_size, index_offset, comment_size = EOCD.unpack(footer)
    require(magic == b"PK\x05\x06" and comment_size == disk == index_disk == 0, "unsupported ZIP footer")
    require(disk_count == count and 0 < count <= caps["entries"], "unsupported ZIP entry count")
    require(0 < index_size <= caps["central_directory_bytes"], "central directory cap failed")
    require(index_offset + index_size + EOCD.size == remote.total, "unexpected ZIP directory location")
    members = zip_members(remote.get("ZIP central directory", index_size, index_offset), count)
    train = [entry for entry in members if entry[0].name == "train.json"]
    require(len(train) == 1, "ZIP must have exactly one train.json archive member")
    require(all(0 <= entry[7] < index_offset for entry in members), "invalid member offset")
    require(len({entry[7] for entry in members}) == count, "ambiguous member offsets")
    _, _, flags, method, crc, packed, unpacked, member_offset = train[0]
    require(flags & ~(2048 | 8 | 6) == 0 and method in (0, 8), "unsupported train member encoding")
    require(0 < packed <= caps["train_compressed_bytes"], "train compressed cap failed")
    require(0 < unpacked <= caps["train_uncompressed_bytes"], "train uncompressed cap failed")
    next_offset = min([entry[7] for entry in members if entry[7] > member_offset] + [index_offset])
    require(member_offset + LOCAL.size < next_offset, "overlapping local headers")
    receipt["archive_index"] = {
        "archive_bytes": remote.total,
        "member_count": count,
        "train_member_count": len(train),
        "train_compressed_bytes": packed,
        "train_uncompressed_bytes": unpacked,
        "train_crc32": f"{crc:08x}",
    }
    return train[0], next_offset


def extract_train(remote, entry, next_offset):
    _, name, flags, method, crc, packed, unpacked, offset = entry
    fixed_header = remote.get("train local header", LOCAL.size, offset)
    magic, _, local_flags, local_method, _, _, local_crc, local_packed, local_unpacked, name_len, extra_len = LOCAL.unpack(fixed_header)
    require(magic == b"PK\x03\x04" and (local_flags, local_method) == (flags, method), "local header conflicts")
    require(name_len == len(name), "local name length conflicts")
    expected_local = tuple(zip((local_crc, local_packed, local_unpacked), (crc, packed, unpacked)))
    require(all(got == expected or (flags & 8 and got == 0) for got, expected in expected_local), "local CRC or size conflicts")
    contents = offset + LOCAL.size + name_len + extra_len
    require(contents + packed <= next_offset, "train member overlaps following member")
    require(remote.get("train local filename", name_len, offset + LOCAL.size) == name, "local name conflicts")
    payload = remote.get("train compressed data", packed, contents)
    if method == 8:
        decompressor = zlib.decompressobj(-15)
        try:
            raw = decompressor.decompress(payload, unpacked + 1)
        except zlib.error:
            raise GateError("invalid train DEFLATE stream") from None
        require(decompressor.eof and not decompressor.unused_data and not decompressor.unconsumed_tail,
                "invalid train DEFLATE bounds")
    else:
        raw = payload
    require(len(raw) == unpacked and zlib.crc32(raw) == crc, "train size or CRC does not match the directory")
    return raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--expected-size", type=int, help="publisher size confirmed separately by HEAD and Git metadata")
    parser.add_argument("--confirmed-index", type=Path, help="verified metadata receipt before reading the training member")
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    p_bytes = (BASE / "protocol.json").read_bytes()
    lock = json.loads((BASE / "lock.json").read_bytes())
    require(digest(p_bytes) == lock["protocol_sha256"], "protocol has changed")
    protocol = json.loads(p_bytes)
    caps = protocol["caps"]
    expected_size = args.expected_size
    require(expected_size is None or EOCD.size < expected_size <= caps["archive_bytes"], "invalid expected archive size")
    require(args.index_only or args.confirmed_index is not None, "training payload requires confirmed ZIP metadata")
    url = protocol["sources"]["raw_url"]
    remote = ExactRanges(url, caps["archive_bytes"])
    receipt = {
        "protocol_sha256": digest(p_bytes),
        "publisher_url": url,
        "expected_archive_bytes": expected_size,
        "test_development_annotation_payloads_requested": 0,
        "trial_report_payloads_requested": 0,
        "events": remote.events,
    }
    status = 0
    try:
        member, next_offset = index_archive(remote, caps, receipt, expected_size)
        receipt["state"] = "archive index verified"
        if not args.index_only:
            confirmed = json.loads(args.confirmed_index.read_bytes())
            require(confirmed["archive_index"] == receipt["archive_index"], "replayed index metadata disagrees")
            require(confirmed["events"] == receipt["events"], "replayed index range fingerprints disagree")
            raw = extract_train(remote, member, next_offset)
            receipt["train_member"] = {"bytes": len(raw), "sha256": digest(raw)}
            with (BASE / "train.private.json").open("xb") as f:
                f.write(raw)
            receipt["state"] = "training annotation member verified"
    except GateError as exc:
        receipt.update(state="stopped at source gate", reason=str(exc))
        status = 2
    with args.receipt.open("x") as f:
        f.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(receipt["state"])
    if status:
        print(receipt["reason"])
    return status


if __name__ == "__main__":
    raise SystemExit(main())
