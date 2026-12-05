#!/usr/bin/env python3
"""Invented Georgia ZIPs and exact-tokenizer role geometry, without live source rows."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import census_capacity as original
import census_projected_capacity as projected
from fixture_census_capacity import encode, mock_data, rejected
from ohio_projection import Tract
from qualify_georgia import GEOMETRY, project_archive, qualify_grid, roles_for_georgia, seal_role, select
from zip_metadata import parse_central, parse_tail


def generated_archive(schema, *, invalid_population=False):
    geo, seg = mock_data(schema)
    gi, si = (schema[name]["indices_zero_based"] for name in ("geo_header", "segment_01"))
    for g, s in zip(geo, seg, strict=True):
        g[gi["STUSAB"]] = s[si["STUSAB"]] = "GA"
        g[gi["STATE"]] = "13"
        g[gi["GEOCODE"]] = "13" + g[gi["GEOCODE"]][2:]
        g[gi["GEOID"]] = g[gi["GEOID"]][:9] + g[gi["GEOCODE"]]
    if invalid_population:
        seg[3][si["P0010001"]] = "7"
    with BytesIO() as memory:
        with ZipFile(memory, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("ga000012020.pl", encode(seg))
            archive.writestr("ga000022020.pl", b"intentionally not a pipe record")
            archive.writestr("ga000032020.pl", b"also deliberately not a pipe record")
            archive.writestr("gageo2020.pl", encode(geo))
        raw = memory.getvalue()
    tail = raw[-22:]
    count, offset, length = parse_tail(tail, len(raw))
    directory = raw[offset:offset + length]
    authority = {"state_fips": "13", "state_abbreviation": "GA", "county_metadata_ceiling": 3,
                 "required_foil_county_families": 1, "opened_members": {"geo_header": "gageo2020.pl",
                                                                      "segment_01": "ga000012020.pl"},
                 "archive_bytes": len(raw), "directory_offset": offset, "directory_bytes": length,
                 "members": parse_central(directory, count, offset), "eocd_sha256": sha256(tail).hexdigest(),
                 "directory_sha256": sha256(directory).hexdigest()}
    return raw, authority


def verify_archive():
    schema = original._lock(original.ROOT / "SOURCE_LOCK.json")["schema"]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        raw, authority = generated_archive(schema)
        archive = root / "invented-ga.zip"
        archive.write_bytes(raw)
        archive.chmod(0o600)
        pin = {"archive_sha256": sha256(raw).hexdigest()}
        aggregate, audits, no_rows = project_archive(archive, authority, schema, pin, projected=projected, capture=False)
        assert no_rows == () and aggregate["county_families_considered"] == 3
        assert aggregate["county_families_with_distinct_same_digit_width_triad_plus_foil"] == 1
        assert aggregate["tract_pop100_p0010001_exact"] == 14 and all(
            audit["publisher_rows"] == aggregate["joined_publisher_records"] for audit in audits.values())
        second, second_audits, tracts = project_archive(archive, authority, schema, pin, projected=projected, capture=True)
        assert second == aggregate and second_audits == audits and len(tracts) == 14
        assert all(tract.code.startswith("13") for tract in tracts)
        rejected(lambda: project_archive(archive, authority, schema, {"archive_sha256": "0" * 64},
                                         projected=projected, capture=False), "owner_archive_digest_or_size")

        bad_raw, bad_authority = generated_archive(schema, invalid_population=True)
        archive.write_bytes(bad_raw)
        rejected(lambda: project_archive(archive, bad_authority, schema, {"archive_sha256": sha256(bad_raw).hexdigest()},
                                         projected=projected, capture=False), "pop100_segment01_disagreement")


def fake_tracts(families):
    rows = []
    for index in range(800, 800 + families):
        county = f"13{index:03d}"
        for tract, population in enumerate((1341, 2462, 3573, 4684), 1):
            code = county + f"{tract:06d}"
            rows.append(Tract(county, code, "1400000US" + code, 10 * index + tract, population, population))
    return tuple(rows)


def verify_geometry(model_root):
    from llama_tokenizer_canary import ASSISTANT_SUFFIX
    from numerical_formats import NumericalCodec

    roles = roles_for_georgia()
    codec, key = NumericalCodec(model_root), bytes(range(32))
    rows = fake_tracts(25)
    selected = select(roles, rows, key, codec, ASSISTANT_SUFFIX)
    assert selected.audit["matched_position_counts"] == [6] * 4
    assert selected.audit["preassignment_position_capacity"] == [25] * 4
    wire, owner = seal_role(roles, selected, key, ASSISTANT_SUFFIX)
    assert wire == seal_role(roles, selected, key, ASSISTANT_SUFFIX)[0]
    assert {row["id"] for row in wire["rows"]} == {row["id"] for row in owner["rows"]}
    assert all(len(row["input_ids"]) == GEOMETRY["width"] and tuple(row["input_ids"][-2:]) == (16533, 25)
               for row in wire["rows"])
    assert all(len(case["pairs"]) == 54 and case["late_sites"] == {"answer_prefix_colon": 104, "last_menu_token": 97}
               and all(hi - lo == 9 for lo, hi in case["row_spans"]) for case in wire["cases"])
    missing = select(roles, rows[:92], key, codec, ASSISTANT_SUFFIX)
    assert not missing.audit["source_passed"] and not missing.assigned
    nominated = selected.assigned[0]
    views = roles.render_family(nominated[1].candidate, nominated[0], key)
    rejected(lambda: qualify_grid(roles, roles.qualify_grid, views, codec, ASSISTANT_SUFFIX[:-1], max_tokens=160),
             "late_position_not_final_menu_or_assistant_colon")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-root", type=Path, required=True)
    verify_archive()
    verify_geometry(parser.parse_args().tokenizer_root)
    print("Generated Georgia archive authority, exact 105-token geometry, full balanced role, and all-or-none checks passed.")


if __name__ == "__main__":
    main()
