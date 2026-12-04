"""Generated-only tests for complete-span membership and blind donor custody."""

from argparse import Namespace
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import donor_source as donor


geo = donor.geometry


def digest(label):
    return sha256(label.encode()).hexdigest()


def fake_family(index):
    # The first six cases exercise both sides of the boundary, empty E, and
    # a stock geometry match miss that cannot affect donor eligibility.
    kind = index if index < 6 else 0
    question = 110 if kind == 5 else 550
    want_no_foil = kind in (3, 4, 5)
    old_blocks = [0] if kind == 3 else [0, 1]
    evidence = [] if kind == 3 else list(geo.position_span(1, question))
    candidates = [] if want_no_foil else [{"positions": [position + 64 for position in evidence],
                  "total_distance": len(evidence) * 64, "within_64": len(evidence)}]
    status = ("empty_nonanchor" if kind == 3 else "no_caliper_assignment") if want_no_foil else "matched"
    bands = ([64, 66], [63, 65], [60, 64], [40, 42], [80, 83], [109, 110])
    case = {"id": digest(f"invented-donor-case-{index}"), "width": 640, "question_start": question,
            "preoption": 619, "receiver": 620, "anchor": list(range(1, 64)), "evidence": evidence,
            "backgrounds": candidates, "match_status": status}
    order = donor.WORLDS[index % 3:] + donor.WORLDS[:index % 3]
    normal = [0, 1] if index % 2 else [1, 0]
    worlds = [{"role": role, "expected": normal[::-1] if role == "changed" else normal} for role in order]
    label = {"id": case["id"], "family": digest(f"invented-donor-family-{index}"), "worlds": worlds,
             "geometries": {"aligned_short": {"width": 640, "question_start": question, "query_rows": [639],
                                              "native_eligible": True, "evidence_blocks": old_blocks,
                                              "gold_span": bands[kind]}}}
    return case, label


def fake_authority(directory):
    out = directory / "overlay"
    geo_stage, layout_stage = directory / "geometry", directory / "owner"
    for folder in (geo_stage, layout_stage):
        folder.mkdir(mode=0o700)
    args = Namespace(geometry_stage=geo_stage, layout_stage=layout_stage, out=out,
                     protocol=donor.HERE / "PROTOCOL.md", protocol_sha256=donor.PROTOCOL_PIN)
    blind, labels = map(list, zip(*(fake_family(i) for i in range(donor.CASES)), strict=True))
    ancestry = {name: digest(name) for name in ("source_receipt_sha256", "source_wire_sha256", "source_key_sha256")}
    parent = geo.write(layout_stage / "layout.safe.json", {"width": 8192, "held_groups": donor.CASES, **ancestry})
    key_path = layout_stage / "short.key.private.json"
    key = geo.write(key_path, {"study": geo.LAYOUT_STUDY, "rows": labels})
    wire, tokenizer = digest("invented token wire, never materialized"), digest("invented tokenizer")
    layout = geo.write(layout_stage / "short.safe.json", {"study": geo.LAYOUT_STUDY, "held_groups": donor.CASES,
                       "aligned_short_eligible_groups": donor.CASES, "wire_sha256": wire, "key_sha256": key,
                       "parent_layout_sha256": parent, "tokenizer_sha256": tokenizer, **ancestry})
    inherited = {"strict_layout_sha256": layout, "key_sha256": key, "wire_sha256": wire,
                 "parent_layout_sha256": parent, "tokenizer_sha256": tokenizer}
    args.geometry_manifest_sha256, _ = geo.freeze(geo_stage, blind, [
        {"available_foil_tokens": 128, "nonanchor_overlaps_sham": False} for _ in blind], inherited)
    return args, blind, labels, layout, key_path


def reject(call, reason):
    try:
        call()
    except ValueError as error:
        assert reason in str(error), str(error)
    else:
        raise AssertionError("inconsistent donor fixture unexpectedly admitted")


def verify_row_geometry(blind, labels):
    bad_span = deepcopy(labels[0])
    bad_span["geometries"]["aligned_short"]["gold_span"] = [128, 131]
    reject(lambda: donor.evaluate(blind[0], bad_span, 8192), "outside the original evidence sender")
    escaped = deepcopy(labels[0])
    escaped["geometries"]["aligned_short"]["gold_span"] = [619, 620]
    reject(lambda: donor.evaluate(blind[0], escaped, 8192), "noncausal")
    changed = deepcopy(blind[0])
    changed["evidence"].pop()
    reject(lambda: donor.evaluate(changed, labels[0], 8192), "non-anchor position set")
    leaked_role_order = deepcopy(labels[0])
    leaked_role_order["worlds"][1]["expected"] = leaked_role_order["worlds"][0]["expected"]
    reject(lambda: donor.evaluate(blind[0], leaked_role_order, 8192), "option orientation")


def suspect_overlay(directory, manifest, roster, *, reverse=False):
    directory.mkdir(mode=0o700)
    contaminated = deepcopy(roster)
    if reverse:
        contaminated["rows"][0], contaminated["rows"][1] = contaminated["rows"][1], contaminated["rows"][0]
    else:
        contaminated["rows"][0]["gold_span"] = [2, 5]
    roster_pin = geo.write(directory / donor.PRIVATE, contaminated)
    return geo.write(directory / donor.SAFE, {**manifest, "eligible_roster_sha256": roster_pin})


def fixture(directory):
    args, blind, labels, layout, key_path = fake_authority(directory)
    with patch.object(donor, "GEOMETRY_PIN", args.geometry_manifest_sha256), patch.object(geo, "LAYOUT_PIN", layout):
        verify_row_geometry(blind, labels)
        manifest, roster = donor.compile_overlay(args)
        assert set(roster) == {"study", "rows"} and len(roster["rows"]) == donor.CASES
        assert all(set(row) == {"id", "eligible"} and type(row["eligible"]) is bool for row in roster["rows"])
        assert [item["eligible"] for item in roster["rows"][:6]] == [True, False, False, False, True, True]
        assert [item["id"] for item in roster["rows"]] == [item["id"] for item in blind]
        assert manifest["eligible_families"] == 45 and manifest["ineligible_families"] == 3
        assert manifest["source_only"] and not manifest["answer_orientation_exported"]
        assert donor.compile_overlay(args) == (manifest, roster)
        safe, pin = donor.write_release(args.out, manifest, roster)
        assert args.out.stat().st_mode & 0o777 == 0o700
        assert (args.out / donor.SAFE).stat().st_mode & 0o777 == 0o600
        assert (args.out / donor.PRIVATE).stat().st_mode & 0o777 == 0o600
        assert safe["eligible_roster_sha256"] == sha256((args.out / donor.PRIVATE).read_bytes()).hexdigest()

        with patch.object(donor, "source_layout", side_effect=AssertionError("worker opened owner source layout")):
            assert donor.load_worker(args.out, pin, args.geometry_manifest_sha256, blind) == (safe, roster["rows"])
        reverse = directory / "reordered"
        reversed_pin = suspect_overlay(reverse, manifest, roster, reverse=True)
        reject(lambda: donor.load_worker(reverse, reversed_pin, args.geometry_manifest_sha256, blind), "reordered case")
        reveal = directory / "too-much"
        reveal_pin = suspect_overlay(reveal, manifest, roster)
        reject(lambda: donor.load_worker(reveal, reveal_pin, args.geometry_manifest_sha256, blind), "extra data")
        reject(lambda: donor.load_worker(args.out, digest("wrong receipt"), args.geometry_manifest_sha256, blind), "commitment mismatch")

        obj = key_path.read_bytes()
        key_path.write_bytes(obj + b" ")
        reject(lambda: donor.compile_overlay(args), "commitment mismatch")
        key_path.write_bytes(obj)
        assert donor.compile_overlay(args) == (manifest, roster)
        before = args.geometry_manifest_sha256
        args.geometry_manifest_sha256 = digest("another geometry")
        with patch.object(donor, "source_layout", side_effect=AssertionError("unadmitted geometry opened the owner key")):
            reject(lambda: donor.compile_overlay(args), "locked to the original specificity geometry")
        args.geometry_manifest_sha256 = before


def main():
    with TemporaryDirectory(prefix="generated-donor-eligibility-") as temp:
        fixture(Path(temp))
    print("Generated donor partial-span exclusion, all 48 rows, pins, custody, and minimal worker schema passed.")


if __name__ == "__main__":
    main()
