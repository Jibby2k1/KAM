#!/usr/bin/env python3
"""Source-only Georgia capacity and independent exact native-geometry issuance."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType
from unittest.mock import patch

import census_capacity as original


ROOT = Path(__file__).resolve().parent
STATE, FIPS = "Georgia", "13"
CAPACITY = "kam-georgia-pl2020-cube-structural-capacity-v1"
ISSUANCE = "kam-georgia-pl2020-cube-source-issuance-v1"
ROLE_DOMAIN = "kam-georgia-pl2020-cube-native-role-v1"
WIRE_STUDY = "kam-georgia-pl2020-cube-blind-wire-v1"
OWNER_STUDY = "kam-georgia-pl2020-cube-owner-orientation-v1"
LOCK_PIN = "fb08a42828bf25e1cc8ededb7679005a01ad416eb32a8c3b05318678f3de3a9d"
ACQUISITION_PIN = "a671d3f4acce1c7ff916c10fed81355fc0a4b6a90fb1224c13ddc9ed54806f5d"
HISTORY_PIN = "14dc87ffae52337bea532c558cf3fc402ff98e8593b3ba2c8982151c141f01cc"
REGISTRATION_PIN = "04e45d0ab6fc5184e9147d31f8a8422367fc2022b22cc8cf4fea3ef31c37689b"
PROTOCOL_PIN = "c64b47ee2c0bfeb1661c77c1f5b887bbb66ccbdb2e994b4475959485a306ca40"
ARCHIVE_PIN = "26434588ceab435fa33a138ff999e4187c923a74732fcc488c3a0597b4adebcb"
GEOMETRY = {"width": 105, "last_menu_token": 97, "answer_prefix_colon": 104, "row_span_words": 9}
QUOTA = (6, 6, 6, 6)
MANIFEST_FILES = {"PROSPECT.md", "SOURCE_LOCK.json", "acquisition.safe.json", "HISTORY_AUTHORITY.json",
                  "ROLE_REGISTRATION.safe.json", "build_georgia_lock.py", "qualify_georgia.py", "fixture_georgia.py",
                  "EXECUTION.md"}
ANCESTORS = {
    "census_capacity": "d8b2affbbfc5c6da2c46b32f563641500007a98822629f9fb05eb05245e3d049",
    "zip_metadata": "05a171f2f6126a535c4c5a13ddc3747e4302e26d3c2b9e5a6c47f9dcb733b27f",
    "census_projected_capacity": "81b0c22d07422e5e4d7ac652ee4beb4ca54936c1c60cb5c4c83809f50d9b8044",
    "ohio_projection": "af7b8a2a88fdf14f884309843d5d4122aea97a2a7accfa690e145a799a05075d",
    "ohio_roles": "5569863192f9e9a2160e0ab06f65e0d0b3ad6b2c8023ac1afc85a69c4dd46fab",
    "issue_ohio_engineering": "fc3d38a7256c0d3d6ac3f6d354be115bb7958a5b7a5ec813a42a375a28bf9261",
    "llama_tokenizer_canary": "5f722585353b4bf65119305add459b736bad22c4ae4ca829ab5dc863d790d76e",
    "numerical_formats": "b3f97daefbbc96c7e59d776f3b726f068cd9955142e75713856bbf05f00a270c",
    "issue_texas_prefill": "7e5d5cef6501c1cce86e148d1070b4bf000d94b67f4ffa45c018de0730d78111",
    "qualify_causal": "78ba0050602a52009771551c0eecf421510b19d036f21473e17c888504cd25e2",
    "issue_propagation": "1cadd10e4c7cca571c4e3cb9ecc96ceeade1e697bc812ad7f171a5729cb781f3",
    "propagation_membership": "fdbf8e97c770882f15f5a2a88aecf168af969ab88de24c4f7b7ec29b0047ed21",
    "issue_replication": "fcd4e7656176867e018ede9ada0848d5954e7efd1aadeb70e8c78f519cca9d62",
    "membership": "008cc64b012c4600f2ee2f7bc54f378374e9ae9b7663567f994cc3fa04a45c0f",
    "projected_complement": "576ae0adeeb426e5c848875645b76974a6d5ce658845b7fb22746acc58056f90",
}
require = original.require


def signed(path, pin):
    require(not path.is_symlink(), "declared source authority is not a regular file")
    return original._signed_json(path.read_bytes(), pin)


def check_manifest(pin, *, role):
    require(original._is_pin(pin), "an independent source manifest digest is required")
    raw = (ROOT / "SOURCE.sha256").read_bytes()
    require(sha256(raw).hexdigest() == pin, "source implementation manifest digest differed")
    rows = [line.split("  ") for line in raw.decode("ascii", "strict").splitlines()]
    members = {name: checksum for checksum, name in rows}
    require(set(members) == MANIFEST_FILES and len(rows) == len(members)
            and members["PROSPECT.md"] == PROTOCOL_PIN, "registered source manifest roster changed")
    for name, expected in members.items():
        path = ROOT / name
        require(path.is_file() and not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == expected,
                "staged source file changed")
    modules = ANCESTORS if role else {name: ANCESTORS[name] for name in ("census_capacity", "zip_metadata",
                                                                       "census_projected_capacity")}
    for name, expected in modules.items():
        module = find_spec(name)
        require(module is not None and module.origin and sha256(Path(module.origin).read_bytes()).hexdigest() == expected,
                "exact ancestor code unavailable or changed")


def verify_authorities():
    lock = signed(ROOT / "SOURCE_LOCK.json", LOCK_PIN)
    receipt = signed(ROOT / "acquisition.safe.json", ACQUISITION_PIN)
    require(lock["study"] == "kam-georgia-pl2020-cube-source-lock-v1" and lock["state"] == STATE
            and lock["metadata_only"] is True and lock["ancestor_schema_sha256"] == original.LOCK_SHA256
            and lock["schema"] == original._lock(original.ROOT / "SOURCE_LOCK.json")["schema"],
            "Georgia is not bound to the official original record schema")
    authority = lock["authority"]
    require(authority["state_fips"] == FIPS and authority["state_abbreviation"] == "GA"
            and authority["county_metadata_ceiling"] == 159 and authority["archive_name"] == "ga2020.pl.zip"
            and authority["opened_members"] == {"geo_header": "gageo2020.pl", "segment_01": "ga000012020.pl"}
            and authority["required_foil_county_families"] == sum(QUOTA)
            and receipt["archive_sha256"] == ARCHIVE_PIN, "publisher identity or opened-member allowlist changed")
    require(receipt == {"study": "kam-georgia-pl2020-owner-acquisition-v1", "state": STATE,
                        "source_lock_sha256": LOCK_PIN, "publisher_head_identity_verified": True,
                        "publisher_206_ranges_verified": 2, "record_members_opened": False,
                        **{field: authority[field] for field in ("archive_name", "archive_bytes", "last_modified")},
                        "archive_sha256": ARCHIVE_PIN}, "acquisition does not independently authenticate the source object")
    return authority, lock["schema"], receipt


def project(archive, *, capture=False):
    import census_projected_capacity as projected

    authority, schema, receipt = verify_authorities()
    require(archive.name == authority["archive_name"], "only the exact Georgia archive can enter source qualification")
    return project_archive(archive, authority, schema, receipt, projected=projected, capture=capture)


def project_archive(archive, authority, schema, receipt, *, projected, capture):
    """Use the ancestor counter verbatim, with its approved ASCII projection."""
    names = {name: role for role, name in authority["opened_members"].items()}
    audits, captured = {}, []
    counter = original.county_capacity

    def records(stream, width, length, delimiter):
        role = names[stream.name]
        require(role not in audits, "the named Georgia member opened more than once")
        audits[role] = projected.empty_audit()
        return projected.projected_records(stream, width, length, delimiter, audits[role])

    def typed_tracts(geo_rows, seg_rows, source, layout):
        from ohio_projection import census_projection
        require(not captured and source == authority and layout == schema, "typed record projection escaped source scope")
        aggregate, tracts = census_projection(original, counter, geo_rows, seg_rows, source, layout)
        captured.append(tracts)
        return aggregate

    with original._owner_file(archive, authority["archive_bytes"]) as (stream, status):
        original._authenticate_archive(stream, status, authority, receipt)
        with patch.object(original, "records", records), patch.object(original, "county_capacity",
                                                                      typed_tracts if capture else counter):
            aggregate = original._capacity(stream, authority, schema)
        require(original._snapshot(os.fstat(stream.fileno())) == original._snapshot(status),
                "acquired Georgia archive changed after it was authenticated")
    require(set(audits) == set(authority["opened_members"])
            and all(audit["publisher_rows"] == aggregate["joined_publisher_records"] for audit in audits.values())
            and bool(captured) is capture, "member row counts or typed capture did not reconcile")
    return aggregate, audits, captured[0] if captured else ()


def roles_for_georgia():
    """Reuse the exact checked source-role logic with one new state namespace."""
    import re
    import issue_texas_prefill

    roles = issue_texas_prefill.texas_roles()
    roles.STUDY = ROLE_DOMAIN
    roles.GEOID = re.compile(r"13[0-9]{9}\Z", re.ASCII)
    roles.COUNTY = re.compile(r"13[0-9]{3}\Z", re.ASCII)
    roles.ROW = re.compile(r"(13[0-9]{9}) \| ([1-9][0-9]*)\Z", re.ASCII)
    return roles


def qualify_grid(roles, bare, views, codec, assistant_suffix, *, max_tokens):
    from issue_propagation import late_sites
    from qualify_causal import qualify_registered_grid

    grid = qualify_registered_grid(roles, bare, views, codec, max_tokens=max_tokens)
    late = late_sites(roles, grid, assistant_suffix)
    if (late["answer_prefix_colon"] != GEOMETRY["answer_prefix_colon"]
            or late["last_menu_token"] != GEOMETRY["last_menu_token"]
            or any(len(row) != GEOMETRY["width"] for row in grid.input_ids)
            or any(hi - lo != GEOMETRY["row_span_words"] for lo, hi in grid.row_spans)):
        raise roles.GeometryStop("texas_exact_width_cut_or_whole_row_required")
    return grid


def select(roles, tracts, key, codec, assistant_suffix):
    require(roles.STUDY == ROLE_DOMAIN and all(roles.COUNTY.fullmatch(row.county) for row in tracts),
            "only the independently authorized Georgia county namespace may enter nomination")
    bare = roles.qualify_grid

    def extended(views, native_codec, *, max_tokens):
        return qualify_grid(roles, bare, views, native_codec, assistant_suffix, max_tokens=max_tokens)

    with patch.object(roles, "qualify_grid", extended):
        result = roles.select_ohio(tracts, owner_key=key, codec=codec, candidate_limit=8, max_tokens=160, quotas=QUOTA)
    return roles.Selection(result.assigned, result.audit | {"state": STATE})


def seal_role(roles, selection, key, assistant_suffix):
    from issue_propagation import compile_new_role

    reuse = FunctionType(compile_new_role.__code__, compile_new_role.__globals__ | {
        "ROLE_DOMAIN": ROLE_DOMAIN, "WIRE_STUDY": WIRE_STUDY, "OWNER_STUDY": OWNER_STUDY,
    }, "compile_distinct_georgia_role")
    wire, owner = reuse(roles, selection, key, assistant_suffix)
    kinds = Counter(edge["kind"] for case in wire["cases"] for edge in case["pairs"])
    require(wire["study"] == WIRE_STUDY and owner["study"] == OWNER_STUDY
            and len(wire["rows"]) == len(owner["rows"]) == 864 and len(wire["cases"]) == 24
            and kinds == {"target_swap": 864, "equal_target_swap": 432}
            and {family["county"][:2] for family in owner["source_families"]} == {FIPS}
            and all(type(row) is dict and set(row) == {"id", "case_id", "input_ids"} for row in wire["rows"]),
            "worker geometry or independently graded roster changed at source issue")
    return wire, owner


def base_receipt(aggregate, audits, source_sha256):
    return {"study": CAPACITY, "state": STATE, "source_only": True, "source_stage_sha256": source_sha256,
            "source_lock_sha256": LOCK_PIN, "acquisition_sha256": ACQUISITION_PIN,
            "archive_sha256": ARCHIVE_PIN, "source_capacity": aggregate, "member_audits": audits,
            "tokenizer_geometry_checked": False, "model_role_created": False, "completed_model_forwards": 0,
            "prior_owner_files_opened": False, "individual_identifiers_counts_or_rows_exported": False}


def registration(args):
    require(args.registration_sha256 == REGISTRATION_PIN, "exact source role registration pin is required")
    history = signed(ROOT / "HISTORY_AUTHORITY.json", HISTORY_PIN)
    require(history["permitted_state_fips"] == FIPS and history["excluded_state_fips"] == ["39", "48"]
            and history["known_prior_georgia_census_model_or_reserved_roles"] == 0
            and history["georgia_county_exclusions"] == history["georgia_tract_exclusions"] == [],
            "known project role ledger no longer authorizes the fixed state")
    commitment = signed(ROOT / "ROLE_REGISTRATION.safe.json", args.registration_sha256)
    require(commitment == {"study": "kam-georgia-pl2020-source-role-registration-v1", "archive_lock_sha256": LOCK_PIN,
                           "acquisition_sha256": ACQUISITION_PIN, "protocol_sha256": PROTOCOL_PIN,
                           "history_authority_sha256": HISTORY_PIN, "owner_key_sha256": commitment["owner_key_sha256"],
                           "state_fips": FIPS, "county_role_counts_by_printed_row": list(QUOTA), "candidate_limit": 8,
                           "native_readout_geometry": GEOMETRY, "native_role_authorized": False,
                           "no_prior_owner_files_required": True},
            "Georgia role metadata or scope changed")
    return commitment


def issue(args):
    from issue_ohio_engineering import exclusive_write, signed_key
    from llama_tokenizer_canary import ASSISTANT_SUFFIX, TOKENIZER_SHA256, TOKENIZER_CONFIG_SHA256
    from numerical_formats import NumericalCodec

    commitment = registration(args)
    capacity = signed(args.capacity, args.capacity_sha256)
    require(capacity["study"] == CAPACITY and capacity["source_capacity"]["capacity_passed"] is True
            and capacity["archive_sha256"] == ARCHIVE_PIN and capacity["completed_model_forwards"] == 0,
            "a passing authenticated structural result is required before qualification")
    require(not os.path.lexists(args.output), "new isolated Georgia role output required")
    original._owner_dir(args.output.parent)
    key = signed_key(args.key, commitment["owner_key_sha256"])
    aggregate, audits, tracts = project(args.archive, capture=True)
    require(base_receipt(aggregate, audits, args.stage_sha256) == capacity, "source capacity did not replay exactly")
    roles = roles_for_georgia()
    codec = NumericalCodec(args.tokenizer_root)
    selection = select(roles, tracts, key, codec, ASSISTANT_SUFFIX)
    passed = selection.audit["source_passed"]
    artifacts = {}
    with TemporaryDirectory(prefix=".georgia-source-issue-", dir=args.output.parent) as temporary:
        output = Path(temporary) / "sealed"
        output.mkdir(mode=0o700)
        if passed:
            wire, owner = seal_role(roles, selection, key, ASSISTANT_SUFFIX)
            for folder in ("worker", "owner"):
                (output / folder).mkdir(mode=0o700)
            artifacts["wire_sha256"] = exclusive_write(output / "worker" / "wire.private.json", wire)
            artifacts["orientation_sha256"] = exclusive_write(output / "owner" / "orientation.private.json", owner)
        body = {"study": ISSUANCE, "protocol_sha256": PROTOCOL_PIN, "source_stage_sha256": args.stage_sha256,
                "registration_sha256": args.registration_sha256, "history_authority_sha256": HISTORY_PIN,
                "source_capacity_sha256": args.capacity_sha256, "archive_sha256": ARCHIVE_PIN,
                "state_fips": FIPS, "geometry": selection.audit, "native_readout_geometry": GEOMETRY,
                "geometry_pass": passed, "issued_families_by_target_row": list(QUOTA) if passed else [0] * 4,
                "issued_views": 864 if passed else 0, "target_swaps": 864 if passed else 0,
                "equal_target_swaps": 432 if passed else 0, "tokenizer_sha256": TOKENIZER_SHA256,
                "tokenizer_config_sha256": TOKENIZER_CONFIG_SHA256, "artifacts": artifacts,
                "individual_records_exported": False, "prior_owner_files_opened": False,
                "completed_model_forwards": 0, "scoring_authorized": False}
        pin = exclusive_write(output / "issuance.safe.json", body)
        require(not os.path.lexists(args.output), "Georgia role output appeared during sealing")
        os.rename(output, args.output)
    return pin


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capacity", "issue"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("capacity", "key", "tokenizer-root"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("capacity-sha256", "registration-sha256"):
        parser.add_argument(f"--{name}")
    args = parser.parse_args()
    extras = (args.capacity, args.key, args.tokenizer_root, args.capacity_sha256, args.registration_sha256)
    try:
        role = args.mode == "issue"
        require(all(item is not None for item in extras) if role else all(item is None for item in extras),
                "capacity and role issuance require separate input scopes")
        check_manifest(args.stage_sha256, role=role)
        if role:
            pin = issue(args)
        else:
            require(not os.path.lexists(args.output), "fresh structural aggregate path required")
            original._owner_dir(args.output.parent)
            aggregate, audits, _ = project(args.archive)
            pin = original._publish(args.output, base_receipt(aggregate, audits, args.stage_sha256))
    except (OSError, ValueError, TypeError, KeyError, IndexError, UnicodeError) as exc:
        raise SystemExit(f"Georgia source-only {args.mode} stopped ({type(exc).__name__}).") from None
    print(pin, "issuance.safe.json" if role else "structural safe receipt")


if __name__ == "__main__":
    main()
