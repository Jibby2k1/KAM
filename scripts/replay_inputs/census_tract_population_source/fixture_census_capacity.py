"""Invented ZIP, Census rows and HTTP range responses. No production corpus access."""

from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import census_capacity as census
from zip_metadata import EOCD, parse_central, parse_tail, response_bytes


def rejected(action, reason):
    try:
        action()
    except ValueError as exc:
        assert str(exc) == reason, str(exc)
    else:
        raise AssertionError("unexpected source admission")


def geo_row(index, schema, summary, county, tract=None, population=0, variant="00", component="00"):
    code = "39" + county + (tract or "")
    fields = {"FILEID": "PLST", "STUSAB": "OH", "CHARITER": "000", "LOGRECNO": str(index).zfill(7),
              "SUMLEV": summary, "GEOVAR": variant, "GEOCOMP": component, "STATE": "39", "COUNTY": county,
              "TRACT": tract or "", "GEOCODE": code, "GEOID": f"{summary}{variant}{component}US{code}", "POP100": str(population)}
    row = [""] * schema["geo_header"]["fields"]
    for name, value in fields.items():
        row[schema["geo_header"]["indices_zero_based"][name]] = value
    return row


def seg_row(index, schema, population):
    fields = {"FILEID": "PLST", "STUSAB": "OH", "CHARITER": "000", "CIFSN": "01", "LOGRECNO": str(index),
              "P0010001": str(population)}
    row = [""] * schema["segment_01"]["fields"]
    for name, value in fields.items():
        row[schema["segment_01"]["indices_zero_based"][name]] = value
    return row


def mock_data(schema):
    geo, segment = [], []

    def add(summary, county, tract=None, population=0, **kwargs):
        index = len(geo) + 1
        geo.append(geo_row(index, schema, summary, county, tract, population, **kwargs))
        segment.append(seg_row(index, schema, population))

    add("050", "001")
    add("050", "003")
    add("050", "005")
    for n, value in enumerate((123456001, 123456002, 123456003, 25, 25, 0), 1):
        add("140", "001", f"{n:06d}", value)
    for n, value in enumerate((235001, 235002, 235003, 235003), 1):
        add("140", "003", f"{n:06d}", value)
    for n, value in enumerate((31, 200, 300, 4034), 1):
        add("140", "005", f"{n:06d}", value)
    add("140", "005", "000999", 400, variant="01")
    return geo, segment


def encode(rows):
    return "".join("|".join(row) + "\r\n" for row in rows).encode()


def zip_fixture(geo, segment, authority, schema):
    buffer = BytesIO()
    geo_name, seg_name = (authority["opened_members"][key] for key in ("geo_header", "segment_01"))
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(seg_name, encode(segment))
        archive.writestr("fixture02.pl", b"NOT A VALID CORPUS MEMBER")
        archive.writestr("fixture03.pl", b"NEVER OPEN THIS MEMBER")
        archive.writestr(geo_name, encode(geo))
    payload = buffer.getvalue()
    tail = payload[-EOCD.size:]
    count, offset, width = parse_tail(tail, len(payload))
    directory = payload[offset:offset + width]
    members = parse_central(directory, count, offset)
    inventory = {**authority, "archive_bytes": len(payload), "directory_offset": offset, "directory_bytes": width,
                 "eocd_sha256": census.digest(tail), "directory_sha256": census.digest(directory), "members": members}
    assert census._capacity(buffer, inventory, schema)["tract_pop100_p0010001_exact"] == 14
    with TemporaryDirectory() as private:
        path = Path(private) / "fixture.zip"
        path.write_bytes(payload)
        path.chmod(0o600)
        with census._owner_file(path, len(payload)) as (stream, stat_before):
            pin = {"archive_sha256": census.digest(payload)}
            census._authenticate_archive(stream, stat_before, inventory, pin)
            rejected(lambda: census._authenticate_archive(stream, stat_before, inventory, {"archive_sha256": "0" * 64}),
                     "owner_archive_digest_or_size")
            rejected(lambda: census._authenticate_archive(stream, stat_before, inventory | {"directory_sha256": "0" * 64}, pin),
                     "local_central_directory_drift")


class FakeResponse:
    def __init__(self, status, headers, payload):
        self.status, self.headers, self.payload = status, headers, payload
        self.reads = 0

    def getheader(self, field):
        return self.headers.get(field)

    def read(self, requested):
        self.reads += 1
        assert requested == len(self.payload) + 1
        return self.payload


def http_fixture():
    headers = {"Content-Range": "bytes 978-999/1000", "Content-Length": "22", "Last-Modified": "inv"}
    fallback = FakeResponse(200, headers, b"X" * 22)
    rejected(lambda: response_bytes(fallback, 978, 999, 1000, "inv"), "server_did_not_certify_exact_metadata_range")
    assert fallback.reads == 0
    content_encoding = FakeResponse(206, {**headers, "Content-Encoding": "gzip"}, b"X" * 22)
    rejected(lambda: response_bytes(content_encoding, 978, 999, 1000, "inv"), "server_did_not_certify_exact_metadata_range")
    assert content_encoding.reads == 0
    valid = FakeResponse(206, headers, b"X" * 22)
    assert response_bytes(valid, 978, 999, 1000, "inv") == b"X" * 22 and valid.reads == 1


def main():
    lock = census._lock(census.ROOT / "SOURCE_LOCK.json")
    schema = lock["schema"]
    authority = {**lock["states"]["Ohio"], "county_metadata_ceiling": 3, "required_foil_county_families": 1}
    geo, seg = mock_data(schema)
    result = census.county_capacity(geo, seg, authority, schema)
    assert result["joined_publisher_records"] == 18
    assert result["tract_pop100_p0010001_exact"] == 14
    assert result["zero_count_tracts_excluded"] == 1
    assert result["county_families_with_distinct_same_digit_width_clean_triad"] == 2
    assert result["county_families_with_distinct_same_digit_width_triad_plus_foil"] == 1
    assert result["county_families_clean_triad_but_no_distinct_foil"] == 1
    assert result["county_families_without_clean_triad"] == 1 and result["capacity_passed"]
    assert not census.county_capacity(geo, seg, {**authority, "required_foil_county_families": 2}, schema)["capacity_passed"]
    encoded = json.dumps(result)
    assert "123456001" not in encoded and "39001000001" not in encoded
    mismatched = deepcopy(seg)
    mismatched[3][5] = "0"
    rejected(lambda: census.county_capacity(geo, mismatched, authority, schema), "pop100_segment01_disagreement")
    misjoined = deepcopy(seg)
    misjoined[3][4] = "5"
    rejected(lambda: census.county_capacity(geo, misjoined, authority, schema), "publisher_record_join_or_order")
    rejected(lambda: census.county_capacity(geo, seg[:-1], authority, schema), "publisher_record_count_disagreement")
    invalid_code = deepcopy(geo)
    invalid_code[3][9] = "39111000001"
    rejected(lambda: census.county_capacity(invalid_code, seg, authority, schema), "publisher_geocode_identity")
    duplicate = deepcopy(geo)
    for index in (8, 9, 32):
        duplicate[4][index] = duplicate[3][index]
    rejected(lambda: census.county_capacity(duplicate, seg, authority, schema), "publisher_tract_duplicate")
    zip_fixture(geo, seg, authority, schema)
    http_fixture()
    print("invented Census source metadata, streaming reconciliation and capacity fixtures passed")


if __name__ == "__main__":
    main()
