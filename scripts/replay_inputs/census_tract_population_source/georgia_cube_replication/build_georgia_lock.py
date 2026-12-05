"""Bind independently certified Census HTTP ranges to the acquired Georgia ZIP."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import census_capacity as original
from zip_metadata import BASE, EOCD, HOST, parse_central, parse_tail, require


STATE = "Georgia"
FILE = "ga2020.pl.zip"
SIZE = 35_831_859
MODIFIED = "Thu, 12 Aug 2021 17:18:26 GMT"
ARCHIVE_PIN = "26434588ceab435fa33a138ff999e4187c923a74732fcc488c3a0597b4adebcb"
EOCD_PIN = "5e43964e52b18a32066c5118c7cf06c1df273a1201b91940ce831a872e4a5893"
CENTRAL_PIN = "32ffe844474dac2e2991a0675200c6e4ffaf458b1a766cc5228611059adfacab"
INDEX = f"https://{HOST}{BASE}/{STATE}/"
ARCHIVE_URL = INDEX + FILE
OPENED = {"geo_header": "gageo2020.pl", "segment_01": "ga000012020.pl"}
STUDY = "kam-georgia-pl2020-cube-source-lock-v1"
ACQUISITION_STUDY = "kam-georgia-pl2020-owner-acquisition-v1"


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def write_once(path, value):
    raw = encoded(value)
    with path.open("xb") as output:
        output.write(raw)
    return sha256(raw).hexdigest()


def check_http(raw, status, length, *, span=None):
    lines = raw.decode("ascii", "strict").splitlines()
    authorities = tuple(i for i, line in enumerate(lines) if line.startswith("HTTP/"))
    require(bool(authorities) and lines[authorities[-1]].split()[1] == str(status),
            "Georgia publisher HTTP status differs")
    fields = {}
    for line in lines[authorities[-1] + 1:]:
        if not line:
            break
        name, value = line.split(":", 1)
        name = name.lower()
        if name in ("content-type", "content-length", "last-modified", "content-range", "content-encoding"):
            require(name not in fields, "duplicate Georgia HTTP metadata")
            fields[name] = value.strip()
    require(fields.get("content-type") == "application/zip" and fields.get("content-length") == str(length)
            and fields.get("last-modified") == MODIFIED and fields.get("content-range") == span
            and fields.get("content-encoding") in (None, "identity"), "Georgia publisher metadata differs")


def build(directory, schema):
    eocd = (directory / "tail.raw").read_bytes()
    central = (directory / "central.raw").read_bytes()
    require(sha256(eocd).hexdigest() == EOCD_PIN and sha256(central).hexdigest() == CENTRAL_PIN,
            "publisher Georgia metadata digest changed")
    count, offset, length = parse_tail(eocd, SIZE)
    require(len(central) == length and count == 4, "Georgia central directory length or roster changed")
    members = parse_central(central, count, offset)
    require([row["name"] for row in members] == [f"ga0000{part}2020.pl" for part in (1, 2, 3)] + ["gageo2020.pl"],
            "official Georgia member roster changed")
    check_http((directory / "http-head.headers").read_bytes(), 200, SIZE)
    check_http((directory / "http-get.headers").read_bytes(), 200, SIZE)
    check_http((directory / "http-tail.headers").read_bytes(), 206, EOCD.size,
               span=f"bytes {SIZE - EOCD.size}-{SIZE - 1}/{SIZE}")
    check_http((directory / "http-central.headers").read_bytes(), 206, length,
               span=f"bytes {offset}-{offset + length - 1}/{SIZE}")
    authority = {"state_fips": "13", "state_abbreviation": "GA", "county_metadata_ceiling": 159,
                 "required_foil_county_families": 24, "index_url": INDEX, "archive_url": ARCHIVE_URL,
                 "archive_name": FILE, "archive_bytes": SIZE, "last_modified": MODIFIED,
                 "directory_bytes": length, "directory_offset": offset, "eocd_sha256": EOCD_PIN,
                 "directory_sha256": CENTRAL_PIN, "opened_members": OPENED, "members": members}
    with original._owner_file(directory / FILE, SIZE) as (stream, status):
        original._authenticate_archive(stream, status, authority, {"archive_sha256": ARCHIVE_PIN})
    lock = {"study": STUDY, "metadata_only": True, "publisher": "United States Census Bureau",
            "release": "2020 Census P.L. 94-171 legacy state files, 2021-08-12",
            "ancestor_schema_sha256": original.LOCK_SHA256, "schema": schema,
            "state": STATE, "authority": authority}
    receipt = {"study": ACQUISITION_STUDY, "state": STATE, "source_lock_sha256": sha256(encoded(lock)).hexdigest(),
               "archive_name": FILE, "archive_bytes": SIZE, "last_modified": MODIFIED, "archive_sha256": ARCHIVE_PIN,
               "publisher_head_identity_verified": True, "publisher_206_ranges_verified": 2,
               "record_members_opened": False}
    return lock, receipt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--download", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    args = parser.parse_args()
    schema = original._lock(original.ROOT / "SOURCE_LOCK.json")["schema"]
    lock, receipt = build(args.download, schema)
    for name, body in (("SOURCE_LOCK.json", lock), ("acquisition.safe.json", receipt)):
        print(write_once(args.package / name, body), name)


if __name__ == "__main__":
    main()
