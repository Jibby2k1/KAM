"""Owner-only typed projection of the already sealed Ohio Census member pair."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec
import os
from pathlib import Path
from unittest.mock import patch


LOCK_SHA256 = "13d53828b7150e4a495fc125e332202c23131c8f2785417296c4659c294cf118"
ACQUISITION_SHA256 = "91fd308a0b648bb97255aaf4f1f976683c93b685dbacdf778d375f080ea16689"
CAPACITY_SHA256 = "98fe38accbbb875d705fa4f4d2461269131e7a4a659f3d61fd9ac83492821319"
AMENDMENT_SHA256 = "75de77102320308f25df9f24c2b54c37914703022d5721c0045191555095efb7"
ANCESTORS = {
    "census_capacity": "d8b2affbbfc5c6da2c46b32f563641500007a98822629f9fb05eb05245e3d049",
    "zip_metadata": "05a171f2f6126a535c4c5a13ddc3747e4302e26d3c2b9e5a6c47f9dcb733b27f",
    "census_projected_capacity": "81b0c22d07422e5e4d7ac652ee4beb4ca54936c1c60cb5c4c83809f50d9b8044",
}


def load_ancestors():
    for name, digest in ANCESTORS.items():
        spec = find_spec(name)
        if spec is None or not spec.origin or sha256(Path(spec.origin).read_bytes()).hexdigest() != digest:
            raise ValueError("Ohio projection ancestor module differed from its pinned source")
    import census_capacity as original
    import census_projected_capacity as amended
    return original, amended


@dataclass(frozen=True)
class Tract:
    county: str
    code: str
    geoid: str
    logrecno: int
    header_population: int
    segment_population: int

    @property
    def population(self):
        return self.header_population


@dataclass(frozen=True)
class OhioProjection:
    tracts: tuple[Tract, ...]
    audit: dict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def census_projection(original, county_counter, geo_rows, seg_rows, authority, schema):
    """Observe the original parser's matched rows; publish nothing on any ancestor failure."""
    gi, si = (schema[name]["indices_zero_based"] for name in ("geo_header", "segment_01"))
    pending, tracts = [], []

    def geo_tap():
        for geo in geo_rows:
            require(not pending, "original Ohio member consumption no longer alternates")
            pending.append(geo)
            yield geo

    def segment_tap():
        for seg in seg_rows:
            require(len(pending) == 1, "Ohio member traversal no longer pairs one record per side")
            geo = pending.pop()
            if all(geo[gi[name]] == schema[key] for name, key in
                   (("GEOVAR", "geographic_variant"), ("GEOCOMP", "geographic_component"),
                    ("SUMLEV", "summary_level"))):
                code = original._source_geocode(geo, gi, authority["state_fips"], tract=True)
                first = original._record_identity(geo, gi, authority["state_abbreviation"], schema)
                second = original._record_identity(seg, si, authority["state_abbreviation"], schema)
                header = original._natural(geo[gi["POP100"]], 9)
                segment = original._natural(seg[si["P0010001"]], 9)
                require(first == second, "publisher_record_join_or_order")
                require(header == segment, "pop100_segment01_disagreement")
                tracts.append(Tract(code[:5], code, geo[gi["GEOID"]], first, header, segment))
            yield seg

    # The immutable ancestor still checks every row, selector, count and joined scalar.
    safe = county_counter(geo_tap(), segment_tap(), authority, schema)
    require(not pending, "Ohio member traversal ended on an unpaired row")
    reconcile_projection(tracts, safe, authority["state_fips"])
    return safe, tuple(tracts)


def reconcile_projection(tracts, safe, fips):
    populations = defaultdict(set)
    for row in tracts:
        require(row.code.startswith(fips) and row.county == row.code[:5] and row.geoid == "1400000US" + row.code
                and row.header_population == row.segment_population >= 0, "projected tract identity or populations disagree")
        if row.population:
            populations[row.county].add(row.population)
    clean = [values for values in populations.values() if max(Counter(len(str(value)) for value in values).values()) >= 3]
    require(len(tracts) == len({row.code for row in tracts}) == safe["tract_pop100_p0010001_exact"]
            and len(tracts)-sum(row.population > 0 for row in tracts) == safe["zero_count_tracts_excluded"]
            and len(clean) == safe["county_families_with_distinct_same_digit_width_clean_triad"]
            and sum(len(values) >= 4 for values in clean) == safe["county_families_with_distinct_same_digit_width_triad_plus_foil"],
            "Ohio projection disagrees with independent ancestor capacity")


def project_ohio(archive_dir, acquisition, capacity_receipt, *, protocol_path, protocol_sha256):
    """Open both fixed archives for byte verification, then decode Ohio members only."""
    original, amended = load_ancestors()
    require(original._is_pin(protocol_sha256) and original.digest(protocol_path.read_bytes()) == protocol_sha256,
            "independently supplied Ohio prospect did not match its exact bytes")
    prior = original._signed_json(capacity_receipt.read_bytes(), CAPACITY_SHA256)
    require(prior["source_only"] is True and prior["capacity_passed"] is True
            and prior["completed_model_forwards"] == 0 and prior["model_role_created"] is False
            and prior["source_lock_sha256"] == LOCK_SHA256 and prior["owner_acquisition_sha256"] == ACQUISITION_SHA256
            and prior["projection_amendment"]["protocol_sha256"] == AMENDMENT_SHA256,
            "prior source gate is not the sealed projected census")
    lock = amended._bindings()
    authorities = original._acquisition(acquisition, ACQUISITION_SHA256, lock)
    state = lock["states"]["Ohio"]
    members = {name: role for role, name in state["opened_members"].items()}
    audits, captured = {}, []
    counter = original.county_capacity

    def check_and_capture(geo, seg, authority, schema):
        require(authority == state and not captured, "Ohio projection unexpectedly opened another state")
        safe, tracts = census_projection(original, counter, geo, seg, authority, schema)
        captured.append(tracts)
        return safe

    def records(stream, width, expected_bytes, delimiter):
        require(stream.name in members and members[stream.name] not in audits,
                "Ohio projection opened a nonregistered or repeated member")
        audits[members[stream.name]] = amended.empty_audit()
        return amended.projected_records(stream, width, expected_bytes, delimiter, audits[members[stream.name]])

    with ExitStack() as stack:
        opened = {name: stack.enter_context(original._owner_file(archive_dir / row["archive_name"], row["archive_bytes"]))
                  for name, row in lock["states"].items()}
        for name, (stream, info) in opened.items():
            original._authenticate_archive(stream, info, lock["states"][name], authorities[name])
        with patch.object(original, "records", records), patch.object(original, "county_capacity", check_and_capture):
            result = original._capacity(opened["Ohio"][0], state, lock["schema"])
        require(all(original._snapshot(os.fstat(stream.fileno())) == original._snapshot(info)
                    for stream, info in opened.values()), "archive changed during Ohio projection")
    require(len(captured) == 1 and set(audits) == set(members.values())
            and result == prior["state_capacities"]["Ohio"]
            and audits == prior["projection_amendment"]["members_by_state"]["Ohio"],
            "Ohio row census differed from the exact prior receipt")
    return OhioProjection(captured[0], {"state": "Ohio", "source_capacity": result, "member_audits": audits,
                           "protocol_sha256": protocol_sha256, "acquisition_sha256": ACQUISITION_SHA256,
                           "capacity_sha256": CAPACITY_SHA256, "source_lock_sha256": LOCK_SHA256,
                           "texas_record_members_opened": False, "model_run": False})
