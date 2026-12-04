"""Offline owner-only count of source-qualified Census tract county families."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile
from zlib import error as DeflateError

from zip_metadata import ARCHIVES, EOCD, parse_central, parse_tail, require


ROOT = Path(__file__).resolve().parent
LOCK_SHA256 = "13d53828b7150e4a495fc125e332202c23131c8f2785417296c4659c294cf118"
ACQUISITION = "kam-census-pl2020-owner-acquisition-v1"
HEX = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
DIGITS = re.compile(r"[0-9]+\Z", re.ASCII)
MAX_LINE = 16_384
CAP = 160 * 1024 ** 2


def digest(raw):
    return sha256(raw).hexdigest()


def _is_pin(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def _key_once(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "source_json_duplicate_key")
        result[key] = value
    return result


def _signed_json(raw, expected):
    require(_is_pin(expected) and digest(raw) == expected, "signed_source_json_drift")
    return json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_key_once)


def _owner_dir(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
            and stat.S_IMODE(info.st_mode) in (0o700, 0o2700), "owner_directory_required")


@contextmanager
def _owner_file(path, maximum):
    _owner_dir(path.parent)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                and stat.S_IMODE(info.st_mode) == 0o600 and 0 < info.st_size <= maximum, "owner_file_required_or_size")
        yield stream, info


def _snapshot(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _sha_stream(stream):
    stream.seek(0)
    checksum = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(chunk)
    return checksum.hexdigest()


def _seek_bytes(stream, offset, length):
    stream.seek(offset)
    read = stream.read(length)
    require(len(read) == length, "local_zip_metadata_extent")
    return read


def _authenticate_archive(stream, stat_before, authority, acquisition):
    size = authority["archive_bytes"]
    require(stat_before.st_size == size and _sha_stream(stream) == acquisition["archive_sha256"], "owner_archive_digest_or_size")
    tail = _seek_bytes(stream, size - EOCD.size, EOCD.size)
    count, offset, length = parse_tail(tail, size)
    require((offset, length) == (authority["directory_offset"], authority["directory_bytes"])
            and digest(tail) == authority["eocd_sha256"], "local_eocd_drift")
    cd = _seek_bytes(stream, offset, length)
    require(digest(cd) == authority["directory_sha256"] and parse_central(cd, count, offset) == authority["members"],
            "local_central_directory_drift")
    require(_snapshot(os.fstat(stream.fileno())) == _snapshot(stat_before), "archive_changed_after_hash")


def _lock(lock_path):
    value = _signed_json(lock_path.read_bytes(), LOCK_SHA256)
    states = value["states"]
    require(set(states) == set(ARCHIVES) and value["metadata_only"] is True
            and sum(row["archive_bytes"] for row in states.values()) == value["exact_combined_compressed_bytes"]
            <= value["max_combined_compressed_bytes"] == CAP, "source_lock_role_or_cap")
    return value


def _acquisition(path, pin, lock):
    with _owner_file(path, 16_384) as (source, info):
        raw = source.read(16_385)
        require(len(raw) == info.st_size, "owner_acquisition_size")
    value = _signed_json(raw, pin)
    require(type(value) is dict and set(value) == {"study", "source_lock_sha256", "states", "record_members_opened"}
            and value["study"] == ACQUISITION and value["source_lock_sha256"] == LOCK_SHA256
            and value["record_members_opened"] is False and type(value["states"]) is dict
            and set(value["states"]) == set(lock["states"]), "owner_acquisition_scope")
    for name, row in value["states"].items():
        keys = ("archive_name", "archive_bytes", "last_modified")
        require(type(row) is dict and set(row) == {*keys, "archive_sha256"} and _is_pin(row["archive_sha256"])
                and all(row[key] == lock["states"][name][key] for key in keys), "owner_acquisition_publisher_metadata_drift")
    return value["states"]


def _natural(word, maximum, *, width=None):
    require(0 < len(word) <= maximum and (width is None or len(word) == width) and DIGITS.fullmatch(word),
            "invalid_numeric_source_projection")
    return int(word)


def records(stream, width, expected_bytes, delimiter):
    seen = 0
    for raw in iter(lambda: stream.readline(MAX_LINE + 1), b""):
        seen += len(raw)
        require(len(raw) <= MAX_LINE and seen <= expected_bytes, "record_size_or_expanded_bound")
        row = raw.removesuffix(b"\n").removesuffix(b"\r").decode("utf-8", "strict").split(delimiter)
        require(len(row) == width, "publisher_record_width")
        yield row
    require(seen == expected_bytes, "member_expanded_size_drift")


def _record_identity(row, columns, state_abbreviation, schema):
    require(row[columns["FILEID"]] == schema["file_id"] and row[columns["STUSAB"]].upper() == state_abbreviation
            and row[columns["CHARITER"]] == schema["character_iteration"], "publisher_record_authority")
    number = _natural(row[columns["LOGRECNO"]], 7)
    require(number != 0, "publisher_record_number_zero")
    return number


def _source_geocode(geo, indexes, state_fips, *, tract):
    state, county = (geo[indexes[field]] for field in ("STATE", "COUNTY"))
    require(state == state_fips and _natural(county, 3, width=3) > 0, "publisher_state_or_county_identity")
    code = state + county
    if tract:
        suffix = geo[indexes["TRACT"]]
        _natural(suffix, 6, width=6)
        code += suffix
    prefix = "1400000US" if tract else "0500000US"
    require(geo[indexes["GEOCODE"]] == code and geo[indexes["GEOID"]] == prefix + code, "publisher_geocode_identity")
    return code


def county_capacity(geo_rows, seg_rows, authority, schema):
    gi, si = (schema[key]["indices_zero_based"] for key in ("geo_header", "segment_01"))
    state_abbr, state_fips = authority["state_abbreviation"], authority["state_fips"]
    jurisdictions, seen_tracts, by_county = set(), set(), defaultdict(set)
    rows_read, previous, nonpositive = 0, 0, 0
    for geo, seg in zip_longest(geo_rows, seg_rows):
        require(geo is not None and seg is not None, "publisher_record_count_disagreement")
        rows_read += 1
        first = _record_identity(geo, gi, state_abbr, schema)
        second = _record_identity(seg, si, state_abbr, schema)
        require(first == second > previous and _natural(seg[si["CIFSN"]], 2) == 1, "publisher_record_join_or_order")
        previous = first
        summary, variant, component = (geo[gi[name]] for name in ("SUMLEV", "GEOVAR", "GEOCOMP"))
        _natural(summary, 3, width=3)
        if variant != schema["geographic_variant"] or component != schema["geographic_component"]:
            continue
        if summary == "050":
            county = _source_geocode(geo, gi, state_fips, tract=False)
            require(county not in jurisdictions, "publisher_county_duplicate")
            jurisdictions.add(county)
        elif summary == schema["summary_level"]:
            code = _source_geocode(geo, gi, state_fips, tract=True)
            require(code not in seen_tracts, "publisher_tract_duplicate")
            seen_tracts.add(code)
            header_pop = _natural(geo[gi["POP100"]], 9)
            segment_pop = _natural(seg[si["P0010001"]], 9)
            require(header_pop == segment_pop, "pop100_segment01_disagreement")
            if header_pop > 0:
                by_county[code[:5]].add(header_pop)
            else:
                nonpositive += 1
    require(len(jurisdictions) == authority["county_metadata_ceiling"] and bool(seen_tracts)
            and all(tract[:5] in jurisdictions for tract in seen_tracts), "publisher_county_roster_or_orphan_tract")
    clean = foil = 0
    for county in jurisdictions:
        populations = by_county.get(county, ())
        same_length = Counter(len(str(value)) for value in populations)
        if max(same_length.values(), default=0) >= 3:
            clean += 1
            foil += len(populations) >= 4
    return {"joined_publisher_records": rows_read, "county_families_considered": len(jurisdictions),
            "tract_pop100_p0010001_exact": len(seen_tracts), "zero_count_tracts_excluded": nonpositive,
            "county_families_with_distinct_same_digit_width_clean_triad": clean,
            "county_families_with_distinct_same_digit_width_triad_plus_foil": foil,
            "county_families_clean_triad_but_no_distinct_foil": clean - foil,
            "county_families_without_clean_triad": len(jurisdictions) - clean,
            "target_foil_families": authority["required_foil_county_families"],
            "capacity_passed": foil >= authority["required_foil_county_families"]}


def _capacity(stream, authority, schema):
    with ZipFile(stream) as archive:
        info = archive.infolist()
        observed = [{"name": row.filename, "compression_method": row.compress_type, "flags": row.flag_bits,
                     "crc32": f"{row.CRC:08x}", "compressed_bytes": row.compress_size,
                     "expanded_bytes": row.file_size, "local_header_offset": row.header_offset} for row in info]
        require(observed == authority["members"], "archive_library_metadata_drift")
        geo, seg = (archive.getinfo(authority["opened_members"][key]) for key in ("geo_header", "segment_01"))
        with archive.open(geo) as gh, archive.open(seg) as dw:
            return county_capacity(records(gh, schema["geo_header"]["fields"], geo.file_size, schema["delimiter"]),
                                   records(dw, schema["segment_01"]["fields"], seg.file_size, schema["delimiter"]),
                                   authority, schema)


def run(archive_dir, acquisition, owner_pin, *, lock_path=ROOT / "SOURCE_LOCK.json"):
    lock = _lock(lock_path)
    owner = _acquisition(acquisition, owner_pin, lock)
    with ExitStack() as stack:
        opened = {name: stack.enter_context(_owner_file(archive_dir / row["archive_name"], row["archive_bytes"]))
                  for name, row in lock["states"].items()}
        for name, (stream, info) in opened.items():
            _authenticate_archive(stream, info, lock["states"][name], owner[name])
        results = {name: _capacity(stream, lock["states"][name], lock["schema"]) for name, (stream, _) in opened.items()}
        require(all(_snapshot(os.fstat(stream.fileno())) == _snapshot(info) for stream, info in opened.values()),
                "archive_changed_during_census")
    return {"study": lock["study"], "source_only": True, "source_lock_sha256": LOCK_SHA256,
            "owner_acquisition_sha256": owner_pin, "unit": "persons", "state_capacities": results,
            "capacity_passed": all(result["capacity_passed"] for result in results.values()),
            "tokenizer_geometry_checked": False, "model_role_created": False, "completed_model_forwards": 0,
            "individual_identifiers_counts_or_rows_exported": False}


def _publish(path, value):
    _owner_dir(path.parent)
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    with NamedTemporaryFile(prefix=".census-source-", dir=path.parent) as target:
        target.write(raw)
        target.flush()
        os.fsync(target.fileno())
        os.link(target.name, path)
    return digest(raw)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--acquisition", type=Path, required=True)
    parser.add_argument("--acquisition-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        require(not os.path.lexists(args.output), "immutable_aggregate_path_required")
        _owner_dir(args.output.parent)
        value = run(args.archive_dir, args.acquisition, args.acquisition_sha256)
        print(_publish(args.output, value))
    except (OSError, KeyError, TypeError, UnicodeError, ValueError, BadZipFile, DeflateError):
        raise SystemExit("Census source capacity stopped (source authority, record structure, or owner I/O)") from None


if __name__ == "__main__":
    main()
