"""Invented county locators, complementary publisher bytes and exact native geometry."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from fixture_issue_texas_prefill import invented_rows
import issue_replication as replication
import issue_texas_prefill as source
import membership
from projected_complement import project_authenticated_stream
from zip_metadata import EOCD, parse_central, parse_tail


OLD_CAUSAL_KEY = bytes(range(32))
NEW_KEY = bytes(reversed(range(32)))


def stop(call, snippet):
    try:
        call()
    except ValueError as error:
        assert snippet in str(error), str(error)
    else:
        raise AssertionError(f"expected a protected stop at {snippet}")


def export(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"))+"\n").encode()


def build_history(roles, tracts):
    groups = tuple(tuple(tracts[i:i+4]) for i in range(0, 96*4, 4))
    require = membership.require
    require(roles.STUDY == membership.CAUSAL_DOMAIN and len(groups) == 96, "invalid invented authority")
    stock, discovery, hidden = [], [], []
    for i, group in enumerate(groups):
        county = group[0].county
        if i < 48:
            identity = membership.sha(county.encode())
        else:
            identity = roles.opaque(OLD_CAUSAL_KEY, "causal-family", county)
        if i < 72:
            family = {"family": identity, "position": i%4, "county": county,
                      "carrier_rows": [vars(row).copy() for row in group[:3]], "foil_row": vars(group[3]).copy()}
            (stock if i < 48 else discovery).append(family)
        else:
            hidden.append({"family_id": identity, "target_row": i%4,
                           "member_logrecnos": [x.logrecno for x in group], "geometry_sha256": "a"*64})
    first = export({"study": membership.STOCK_STUDY, "source_families": sorted(stock, key=lambda row: row["family"]),
                    "rows": [{"opaque_never_decoded": "prior view label"}]})
    second = export({"study": membership.DISCOVERY_STUDY, "source_families": sorted(discovery, key=lambda row: row["family"]),
                     "rows": [{"opaque_never_decoded": "prior view label"}]})
    hold = export({"study": membership.CONFIRM_STUDY, "rows": sorted(hidden, key=lambda row: row["family_id"])})
    # A deliberate non-JSON view array can never pass a production full-file pin.
    # It independently proves that the selective branch parses only the locator slice.
    skip_labels = first.replace(b'{"opaque_never_decoded":"prior view label"}', b'UNDECODED')
    stock_roles = membership.parse_old_family_locators(first, membership.STOCK_STUDY, 48)
    assert membership.parse_old_family_locators(skip_labels, membership.STOCK_STUDY, 48) == stock_roles
    assert all(len(item.logrecnos) == 4 for item in stock_roles)
    stop(lambda: membership.parse_old_family_locators(first.replace(b'"header_population":1341', b'"header_population":false', 1),
                                                      membership.STOCK_STUDY, 48), "population fields")
    old_roles = membership.PriorRoles(stock_roles, membership.parse_old_family_locators(second, membership.DISCOVERY_STUDY, 24),
                                      membership.parse_confirmation_locators(hold), "b"*64)
    forbidden_field = json.loads(hold)
    forbidden_field["rows"][0]["input_ids"] = [1, 2, 3]
    stop(lambda: membership.parse_confirmation_locators(export(forbidden_field)), "nonlocator")
    return old_roles, (first, second, hold)


def demo_archive(amended, tracts, *, poison_reserved=(), poison_fresh=()):
    lock = amended._bindings()
    schema = lock["schema"]
    gi, si = (schema[name]["indices_zero_based"] for name in ("geo_header", "segment_01"))
    county_count = len(tracts)//4
    geo, seg = [], []
    assert len(tracts) == county_count*4

    def pair(summary, seq, county, address, geoid, value):
        g, s = [b""]*schema["geo_header"]["fields"], [b""]*schema["segment_01"]["fields"]
        for key, token in {"FILEID": "PLST", "STUSAB": "TX", "SUMLEV": summary, "GEOVAR": "00", "GEOCOMP": "00",
                           "CHARITER": "000", "LOGRECNO": str(seq), "STATE": "48", "COUNTY": county[2:5],
                           "TRACT": address[5:11], "GEOID": geoid, "GEOCODE": address}.items():
            g[gi[key]] = token.encode()
        for key, token in {"FILEID": "PLST", "STUSAB": "TX", "CHARITER": "000", "LOGRECNO": str(seq), "CIFSN": "01"}.items():
            s[si[key]] = token.encode()
        population = b"\xff" if seq in (*poison_reserved, *poison_fresh) else str(value).encode()
        g[gi["POP100"]], s[si["P0010001"]] = population, population
        geo.append(b"|".join(g)+b"\r\n")
        seg.append(b"|".join(s)+b"\r\n")

    for i in range(county_count):
        group = tracts[i*4:i*4+4]
        county = group[0].county
        pair("050", (i+1)*10, county, county, "0500000US"+county, 0)
        for row in group:
            pair("140", row.logrecno, county, row.code, row.geoid, row.population)
    file = BytesIO()
    with ZipFile(file, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("txgeo2020.pl", b"".join(geo))
        archive.writestr("tx000012020.pl", b"".join(seg))
        archive.writestr("tx000022020.pl", b"not accessed")
    payload = file.getvalue()
    count, offset, size = parse_tail(payload[-EOCD.size:], len(payload))
    state = dict(lock["states"]["Texas"], county_metadata_ceiling=county_count,
                 members=parse_central(payload[offset:offset+size], count, offset))
    return BytesIO(payload), state, schema


def projection_fixture(ancestor, original, amended, tracts, roles):
    historical, encoded_roles = build_history(roles, tracts)
    reserved_numbers = (tracts[0].logrecno, tracts[48*4].logrecno, tracts[72*4].logrecno)
    assert len(set(reserved_numbers)) == 3
    stream, state, schema = demo_archive(amended, tracts, poison_reserved=reserved_numbers)
    complement, reserved = project_authenticated_stream(ancestor, original, amended, stream, state, schema,
                                                         historical, roles, OLD_CAUSAL_KEY)
    assert len(reserved) == 96 and len(complement.tracts) == 25*4 and complement.audit["reserved_tract_population_fields_decoded"] == 0
    assert complement.audit["reserved_tract_population_fields_skipped"] == 96*4
    assert complement.audit["complement_structurally_qualified_counties"] == 25
    assert complement.tracts == tracts[96*4:]
    stream, state, schema = demo_archive(amended, tracts, poison_fresh=(tracts[-1].logrecno,))
    stop(lambda: project_authenticated_stream(ancestor, original, amended, stream, state, schema,
                                               historical, roles, OLD_CAUSAL_KEY), "non_ascii_analytically_used_field")

    stream, state, schema = demo_archive(amended, tracts)
    role = historical.confirmation[0]
    wrong = membership.RosterEntry(role.family, role.position, (tracts[-1].logrecno, *role.logrecnos[1:]), None, None)
    bad = membership.PriorRoles(historical.stock, historical.discovery, (wrong, *historical.confirmation[1:]), "b"*64)
    stop(lambda: project_authenticated_stream(ancestor, original, amended, stream, state, schema,
                                               bad, roles, OLD_CAUSAL_KEY), "crossed county")
    return complement, reserved, historical, encoded_roles


def receipt_fixture(custody, prior_roles, encoded_roles):
    first, second, hidden = encoded_roles
    stock_owner, discovery_owner, confirmation = map(membership.sha, encoded_roles)
    causal_key = membership.sha(OLD_CAUSAL_KEY)
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        stock, causal = root / "stock", root / "causal"
        for sub in (stock, stock/"owner", causal, causal/"discovery-owner", causal/"confirmation-owner"):
            sub.mkdir(mode=0o700)
        for dest, raw in ((stock/"owner"/"orientation.private.json", first),
                          (causal/"discovery-owner"/"orientation.private.json", second),
                          (causal/"confirmation-owner"/"reservation.private.json", hidden)):
            dest.write_bytes(raw)
            dest.chmod(0o600)
        stock_pin = custody.exclusive_write(stock/"issuance.safe.json", {
            "study": "kam-census-texas-answer-prefill-held-issuance-v1", "job_id": "54255246",
            "view_count": 1728, "geometry_pass": True, "model_run": False,
            "geometry": {"matched_position_counts": [12]*4, "owner_key_sha256": "b"*64},
            "artifacts": {"owner_orientation_sha256": stock_owner},
        })
        causal_pin = custody.exclusive_write(causal/"issuance.safe.json", {
            "study": "kam-census-texas-causal-source-issuance-v1", "job_id": "54259736", "geometry_pass": True,
            "model_run": False, "excluded_prior_counties": 48, "prior_issuance_sha256": stock_pin,
            "prior_orientation_sha256": stock_owner, "geometry": {"owner_key_sha256": causal_key},
            "discovery_families_by_position": [6]*4, "confirmation_families_by_position": [6]*4,
            "confirmation_views_issued": 0, "confirmation_worker_wire_written": False,
            "committed_artifacts": {"discovery_orientation_sha256": discovery_owner,
                                    "confirmation_reservation_sha256": confirmation},
        })
        patches = {"STOCK_RECEIPT": stock_pin, "CAUSAL_RECEIPT": causal_pin, "STOCK_OWNER": stock_owner,
                   "DISCOVERY_OWNER": discovery_owner, "CONFIRM_RESERVATION": confirmation, "CAUSAL_KEY": causal_key}
        with patch.multiple(membership, **patches):
            assert membership.load_prior_roles(stock, causal) == prior_roles
            broken = causal/"confirmation-owner"/"reservation.private.json"
            broken.write_bytes(broken.read_bytes()+b" ")
            stop(lambda: membership.load_prior_roles(stock, causal), "fingerprint differs")


def issue_fixture(model_root):
    ancestor, custody, _, numerical = source.load_dependencies()
    original, amended = ancestor.load_ancestors()
    roles = source.texas_roles()
    roles.STUDY = membership.CAUSAL_DOMAIN
    all_tracts = invented_rows(ancestor, 121)
    complement, reserved, prior_roles, encoded_roles = projection_fixture(ancestor, original, amended, all_tracts, roles)
    receipt_fixture(custody, prior_roles, encoded_roles)
    roles.STUDY = replication.ROLE_DOMAIN
    codec = numerical.NumericalCodec(model_root)
    result = replication.qualify_complement(roles, complement, reserved, codec, NEW_KEY)
    assert result.audit["matched_position_counts"] == [6]*4 and result.audit["qualified_unissued_counties"] == 1
    compiled = replication.compile_replication(roles, result, NEW_KEY)
    wire, owner = compiled
    assert wire["study"] == replication.WIRE_STUDY and owner["study"] == replication.OWNER_STUDY
    assert [row["id"] for row in wire["rows"]] == [row["id"] for row in owner["rows"]]
    assert all(family["county"] not in reserved for family in owner["source_families"])
    assert len(wire["cases"]) == 24 and len(wire["rows"]) == 864 and sum(len(x["pairs"]) for x in wire["cases"]) == 1296
    from collections import Counter
    assert Counter(edge["kind"] for case in wire["cases"] for edge in case["pairs"]) == {"target_swap": 864, "equal_target_swap": 432}
    by_id = {row["id"]: row for row in owner["rows"]}
    for row in wire["rows"]:
        assert set(row) == {"id", "case_id", "input_ids"} and row["input_ids"][-2:] == (16533, 25)
        text = codec.user_text(row["input_ids"][:-2])
        _, query, _, answer = roles.independent_read(text)
        assert query[:5] not in reserved and (362, 426, 356)[answer] == by_id[row["id"]]["answer_token_id"]

    with TemporaryDirectory() as temporary:
        path = Path(temporary)
        args = SimpleNamespace(out=path, job="44", protocol_sha256="1"*64, stage_sha256="2"*64)
        safe, pin = replication.publish(args, custody, complement, result, compiled, "3"*64)
        assert membership.sha(safe.read_bytes()) == pin and len(list(safe.parent.iterdir())) == 3
        output = json.loads(safe.read_bytes())
        assert output["reserved_counts"] == [48,24,24] and output["confirmation_opened_or_regenerated"] is False
        assert output["old_confirmation_handle_pointers_read"] and not output["old_confirmation_geometry_read"]
        assert output["model_run"] is False and output["families_by_position"] == [6]*4
        assert "answer_token_id" not in safe.read_text() and wire["rows"][0]["id"] not in safe.read_text()
        partial = roles.Selection((), {"source_passed": False})
        failed, _ = replication.publish(SimpleNamespace(**(vars(args) | {"job": "45"})),
                                        custody, complement, partial, None, "3"*64)
        assert [p.name for p in failed.parent.iterdir()] == ["issuance.safe.json"]


if __name__ == "__main__":
    issue_fixture(Path(sys.argv[1]))
    print("invented Texas layer-8 role: 96 identifier-only reservations, reserved numeric exclusion and balanced exact 24 passed")
