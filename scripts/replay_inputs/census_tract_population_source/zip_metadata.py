"""Only inspect exact HTTP ZIP tail and central-directory metadata for two fixed Census archives."""

from hashlib import sha256
from http.client import HTTPSConnection
import json
import re
import struct


HOST = "www2.census.gov"
BASE = "/programs-surveys/decennial/2020/data/01-Redistricting_File--PL_94-171"
ARCHIVES = {
    "Ohio": ("oh2020.pl.zip", 51_648_259, "Thu, 12 Aug 2021 17:19:56 GMT"),
    "Texas": ("tx2020.pl.zip", 99_593_751, "Thu, 12 Aug 2021 17:20:44 GMT"),
}
EOCD = struct.Struct("<4s4H2IH")
CENTRAL = struct.Struct("<4s6H3I5H2I")
SAFE_NAME = re.compile(r"[A-Za-z0-9_.-]{1,80}\Z", re.ASCII)
METADATA_CAP = 4096


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def parse_tail(data, size):
    require(len(data) == EOCD.size and size > len(data), "eocd_size")
    signature, disk, cd_disk, disk_count, count, length, offset, comment = EOCD.unpack(data)
    require(signature == b"PK\x05\x06" and disk == cd_disk == comment == 0 and disk_count == count
            and 2 <= count <= 12 and 0 < length <= METADATA_CAP and offset > 0
            and offset + length == size - EOCD.size, "eocd_layout")
    return count, offset, length


def parse_central(data, count, directory_offset):
    pos, rows, names, offsets = 0, [], set(), set()
    for _ in range(count):
        require(pos + CENTRAL.size <= len(data), "central_header_extent")
        (signature, _, _, flags, method, _, _, crc, compressed, expanded, name_len, extra_len, comment_len,
         disk, _, _, origin) = CENTRAL.unpack_from(data, pos)
        pos += CENTRAL.size
        require(signature == b"PK\x01\x02" and method in (0, 8) and not (flags & 1) and disk == 0
                and name_len > 0 and pos + name_len + extra_len + comment_len <= len(data)
                and compressed > 0 and expanded > 0 and origin not in offsets
                and origin + compressed < directory_offset, "central_member_extent_or_flags")
        name = data[pos:pos + name_len].decode("ascii", "strict")
        require(SAFE_NAME.fullmatch(name) and name not in names, "central_member_name")
        names.add(name)
        offsets.add(origin)
        pos += name_len + extra_len + comment_len
        rows.append({"name": name, "crc32": f"{crc:08x}", "compressed_bytes": compressed, "expanded_bytes": expanded,
                     "compression_method": method, "flags": flags, "local_header_offset": origin})
    require(pos == len(data), "central_end")
    return rows


def response_bytes(response, start, end, size, modified):
    """Admission occurs before the first body read, including on servers that ignore Range."""
    expected = end - start + 1
    require(response.status == 206 and response.getheader("Content-Range") == f"bytes {start}-{end}/{size}"
            and response.getheader("Content-Length") == str(expected)
            and response.getheader("Content-Encoding") in (None, "identity")
            and response.getheader("Last-Modified") == modified, "server_did_not_certify_exact_metadata_range")
    payload = response.read(expected + 1)
    require(len(payload) == expected, "metadata_range_size")
    return payload


def _range(path, start, end, size, modified):
    client = HTTPSConnection(HOST, timeout=10)
    try:
        client.request("GET", path, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                                             "If-Unmodified-Since": modified, "Cache-Control": "no-cache"})
        with client.getresponse() as response:
            return response_bytes(response, start, end, size, modified)
    finally:
        client.close()


def probe(state):
    filename, size, modified = ARCHIVES[state]
    path = f"{BASE}/{state}/{filename}"
    tail = _range(path, size - EOCD.size, size - 1, size, modified)
    count, offset, length = parse_tail(tail, size)
    directory = _range(path, offset, offset + length - 1, size, modified)
    return {"archive_bytes": size, "last_modified": modified, "eocd_sha256": sha256(tail).hexdigest(),
            "directory_sha256": sha256(directory).hexdigest(), "directory_offset": offset, "directory_bytes": length,
            "members": parse_central(directory, count, offset)}


if __name__ == "__main__":
    result = {}
    for state in ARCHIVES:
        try:
            result[state] = probe(state)
        except (OSError, ValueError, UnicodeError) as exc:
            result[state] = {"status": str(exc) if type(exc) is ValueError else "metadata_transport_unavailable"}
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
