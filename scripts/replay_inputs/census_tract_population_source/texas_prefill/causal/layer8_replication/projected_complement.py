"""Authenticate Texas and project population values only outside the reserved county roles."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import zip_longest
import os
from unittest.mock import patch

from membership import Locator, require, resolve


@dataclass(frozen=True, repr=False)
class Complement:
    tracts: tuple = field(repr=False)
    audit: dict


def records(original, amended, stream, width, expected_bytes, delimiter):
    """Retain exact record bytes and width; decode only fields accessed by the caller."""
    require(delimiter == "|", "registered literal pipe required")
    seen = 0
    for raw in iter(lambda: stream.readline(original.MAX_LINE + 1), b""):
        seen += len(raw)
        require(len(raw) <= original.MAX_LINE and seen <= expected_bytes, "publisher record size or total changed")
        parts = raw.removesuffix(b"\n").removesuffix(b"\r").split(b"|")
        require(len(parts) == width, "publisher field count changed")
        yield amended.ProjectedRow(parts)
    require(seen == expected_bytes, "published expanded member bytes changed")


def complete_geo(original, row, indexes, schema):
    summary, variant, component = (row[indexes[key]] for key in ("SUMLEV", "GEOVAR", "GEOCOMP"))
    original._natural(summary, 3, width=3)
    return summary if variant == schema["geographic_variant"] and component == schema["geographic_component"] else None


def geofile_locators(original, georows, authority, schema):
    """First traversal has no population-column access on any record."""
    gi = schema["geo_header"]["indices_zero_based"]
    abbr, fips = authority["state_abbreviation"], authority["state_fips"]
    locators, jurisdictions, codes = {}, set(), set()
    previous, rows = 0, 0
    for geo in georows:
        seq = original._record_identity(geo, gi, abbr, schema)
        require(seq > previous, "publisher geographic record order changed")
        rows += 1
        previous = seq
        summary = complete_geo(original, geo, gi, schema)
        if summary == "050":
            county = original._source_geocode(geo, gi, fips, tract=False)
            require(county not in jurisdictions, "duplicated publisher county identifier")
            jurisdictions.add(county)
        elif summary == schema["summary_level"]:
            code = original._source_geocode(geo, gi, fips, tract=True)
            require(code not in codes, "duplicated publisher tract identifier")
            codes.add(code)
            locators[seq] = Locator(code, code[:5], seq)
    require(len(jurisdictions) == authority["county_metadata_ceiling"] and bool(locators)
            and {item.county for item in locators.values()}.issubset(jurisdictions), "native geographic jurisdiction roster changed")
    return locators, jurisdictions, rows


def complement_values(ancestor, original, geo_rows, seg_rows, authority, schema, locators, reserved):
    """Keep publisher joins exact on all records; no decode of reserved numerical fields."""
    gi, si = (schema[name]["indices_zero_based"] for name in ("geo_header", "segment_01"))
    abbr, fips = authority["state_abbreviation"], authority["state_fips"]
    previous = rows = reserved_tracts = 0
    observed, kept = set(), []
    for geo, seg in zip_longest(geo_rows, seg_rows):
        require(geo is not None and seg is not None, "publisher member row counts changed")
        ident = original._record_identity(geo, gi, abbr, schema)
        seg_id = original._record_identity(seg, si, abbr, schema)
        require(ident == seg_id > previous and original._natural(seg[si["CIFSN"]], 2) == 1,
                "publisher member join or native record order changed")
        rows += 1
        previous = ident
        if complete_geo(original, geo, gi, schema) != schema["summary_level"]:
            continue
        address = original._source_geocode(geo, gi, fips, tract=True)
        replay = locators[ident]
        require(replay.code == address and replay.county == address[:5] and ident not in observed,
                "population pass tract locator differs from the first identifier-only projection")
        observed.add(ident)
        if replay.county in reserved:
            reserved_tracts += 1
            continue
        from_geo = original._natural(geo[gi["POP100"]], 9)
        from_segment = original._natural(seg[si["P0010001"]], 9)
        require(from_geo == from_segment, "complement POP100 and P0010001 disagree")
        kept.append(ancestor.Tract(replay.county, replay.code, "1400000US"+replay.code, ident, from_geo, from_segment))
    require(observed == set(locators) and len(kept)+reserved_tracts == len(locators)
            and {row.county for row in kept}.isdisjoint(reserved), "qualified complement and reserved tract counts do not reconcile")
    return tuple(kept), rows, reserved_tracts


def structural_count(tracts):
    by_county = defaultdict(set)
    for tract in tracts:
        if tract.population > 0:
            by_county[tract.county].add(tract.population)
    return sum(len(positive) >= 4 and max(Counter(len(str(x)) for x in positive).values()) >= 3
               for positive in by_county.values())


def project_authenticated_stream(ancestor, original, amended, stream, authority, schema, history, roles, old_key):
    """Keep the original ZIP member/CRC verifier; plug in separate metadata and value passes."""
    def geofile_only(geo, _seg, state, layout):
        return geofile_locators(original, geo, state, layout)

    reader = lambda stream, width, expected_bytes, delimiter: records(
        original, amended, stream, width, expected_bytes, delimiter)

    with patch.object(original, "records", reader), patch.object(original, "county_capacity", geofile_only):
        locators, jurisdictions, geo_count = original._capacity(stream, authority, schema)
    reserved = resolve(history, locators, roles, old_key)
    require(reserved.issubset(jurisdictions), "reserved roles do not resolve to official Texas native county identifiers")

    def paired(geo, seg, state, layout):
        return complement_values(ancestor, original, geo, seg, state, layout, locators, reserved)

    with patch.object(original, "records", reader), patch.object(original, "county_capacity", paired):
        selected, joined, excluded = original._capacity(stream, authority, schema)
    require(joined == geo_count, "identifier-only geofile and joined record totals differ")
    return Complement(selected, {
        "state": "Texas", "joined_publisher_records": joined, "county_jurisdictions": len(jurisdictions),
        "geographic_tract_identifiers": len(locators), "reserved_counties": len(reserved),
        "reserved_tract_population_fields_skipped": excluded, "complement_tracts_exact_dual_population": len(selected),
        "complement_structurally_qualified_counties": structural_count(selected),
        "reserved_tract_population_fields_decoded": 0, "confirmation_model_inputs_opened_or_regenerated": False,
        "ohio_archive_opened": False,
    }), reserved


def project_texas(archive_dir, acquisition, capacity_path, ancestor, history, roles, old_key):
    original, amended = ancestor.load_ancestors()
    prior = original._signed_json(capacity_path.read_bytes(), ancestor.CAPACITY_SHA256)
    require(prior["source_only"] is True and prior["capacity_passed"] is True
            and prior["completed_model_forwards"] == 0 and prior["model_role_created"] is False
            and prior["source_lock_sha256"] == ancestor.LOCK_SHA256
            and prior["owner_acquisition_sha256"] == ancestor.ACQUISITION_SHA256
            and prior["projection_amendment"]["protocol_sha256"] == ancestor.AMENDMENT_SHA256,
            "prior source authority differs from registered projected Texas census")
    lock = amended._bindings()
    state = lock["states"]["Texas"]
    sources = original._acquisition(acquisition, ancestor.ACQUISITION_SHA256, lock)
    require(state["archive_name"] == "tx2020.pl.zip" and state["archive_bytes"] == 99593751
            and state["opened_members"] == {"geo_header": "txgeo2020.pl", "segment_01": "tx000012020.pl"},
            "exact Texas publisher input differs")
    with original._owner_file(archive_dir / "tx2020.pl.zip", state["archive_bytes"]) as (stream, info):
        original._authenticate_archive(stream, info, state, sources["Texas"])
        result, reserved = project_authenticated_stream(ancestor, original, amended, stream, state, lock["schema"],
                                                         history, roles, old_key)
        require(original._snapshot(os.fstat(stream.fileno())) == original._snapshot(info), "archive changed during source-only projection")
    precedent = prior["state_capacities"]["Texas"]
    require(result.audit["joined_publisher_records"] == precedent["joined_publisher_records"]
            and result.audit["county_jurisdictions"] == precedent["county_families_considered"]
            and result.audit["geographic_tract_identifiers"] == precedent["tract_pop100_p0010001_exact"]
            and precedent["county_families_with_distinct_same_digit_width_triad_plus_foil"] == 156,
            "identifier-only census differs from the prior Texas publisher census")
    audit = dict(result.audit, archive_sha256=sources["Texas"]["archive_sha256"], acquisition_sha256=ancestor.ACQUISITION_SHA256,
                 source_lock_sha256=ancestor.LOCK_SHA256, previous_capacity_sha256=ancestor.CAPACITY_SHA256,
                 prior_structural_count=156, expected_complement_if_retained_all_structurally_qualified=60)
    return Complement(result.tracts, audit), reserved
