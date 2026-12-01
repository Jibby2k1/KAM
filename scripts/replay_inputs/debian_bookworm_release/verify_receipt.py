#!/usr/bin/env python3
"""Verify immutable Bookworm preflight pins, scope, and signed byte arithmetic."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = REPO / "results/general_benchmarks_evidence_loss"
NEGATIVE_PLAN = HERE.parent / "debian_release_negatives" / "release-only-plan.json"
PINS = {
    HERE / "plan.json": "9eab1d1e40e0e1367dc5f0df798d7fe77c5871c72bc8e1823e505272cc851c0b",
    RESULTS / "ld-debian-bookworm-release-preflight.json": "c47b8166a3a2747e35b8f175a112a3ef6e7d060ccd9b82fc4efb7daf05b0d173",
    RESULTS / "ld-debian-snapshot-main-source-expansion.json": "16cea9afecc1c16f0c93b9acaf209192405fb53dca2cd3d0290c6e7a38b0cba9",
    RESULTS / "ld-debian-later-release-only-unconditional.json": "7a76183412eb5acb9f2a25a1ed1b3e52e15bd8de3b438450cfe609927f4e7f5b",
    NEGATIVE_PLAN: "1542d79d8092e4b028668ffca7e3b0f70f608863fddf1f1f7943765011996a0e",
}
INDEX_PATHS = {"main/binary-amd64/Packages.xz", "main/source/Sources.xz"}
HEX = re.compile(r"[0-9a-f]{64}")
RAW_FIELDS = {"case_id", "target_group_id", "sham_group_id", "input_rows", "synopses",
              "labels", "examples", "outcomes", "predictions", "common_prefill", "raw_path"}


def load(path):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == PINS[path]
    return json.loads(raw)


def public_scope(value):
    if isinstance(value, dict):
        assert not RAW_FIELDS & value.keys()
        for child in value.values():
            public_scope(child)
    elif isinstance(value, list):
        for child in value:
            public_scope(child)
    elif isinstance(value, str):
        assert not any(item in value for item in ("/private/", "/Users/", "/blue/"))
        assert not re.search(r"(?:^|\n)(Package|Version|Architecture):\s", value)


def index(releases):
    return {(row["requested_import"], row["codename"]): row for row in releases}


def fingerprints(row):
    return {"envelope:" + row["inrelease_sha256"]} | {"index:" + p["sha256"] for p in row["indexes"].values()}


def signed_inventory(releases):
    inventory = {}
    for row in releases:
        assert set(row["indexes"]) == INDEX_PATHS
        for pin in row["indexes"].values():
            key, size = pin["sha256"], pin["bytes"]
            assert HEX.fullmatch(key) and type(size) is int and size > 0
            assert inventory.get(key, size) == size
            inventory[key] = size
    return inventory


def retained_schedule(plan, main, prior, prior_plan):
    original = main["authentication_and_acquisition"]["capture_import_and_signed_release_pins"]
    newer = prior["signed_release_pins"]
    timeline = main["plan"]["plan_time_groups"]["evaluation"]
    source = index(original)
    late = index(newer)
    later_pairs = prior_plan["primary_candidate_utc_cutoff_pairs"] | prior_plan["reserve_candidate_utc_cutoff_pairs"]
    roles, controls, captures = [], set(), set()
    for block in plan["retained_five_block_metadata_scope"]:
        if block.startswith("O"):
            n = int(block[1:])
            pair = timeline[n - 1:n + 1]
            release = source
        else:
            pair = later_pairs[block]
            release = late
        assert len(pair) == 2
        alternate = [release[cutoff, "trixie"] for cutoff in pair]
        same = fingerprints(alternate[0])
        assert same == fingerprints(alternate[1]) and not controls & same
        controls.update(same)
        for cutoff in pair:
            sid = release[cutoff, "sid"]
            assert sid["effective_import"] not in captures
            captures.add(sid["effective_import"])
            roles.extend((sid, release[cutoff, "trixie"]))
    assert len(controls) == 15 and len(captures) == 10
    existing = signed_inventory(original)
    planned = signed_inventory(roles)
    assert all(existing.get(key, size) == size for key, size in planned.items())
    preexisting_cost = sum(size for key, size in planned.items() if key not in existing)
    old_sid = [source[cutoff, "sid"] for cutoff in timeline[4:6]]
    assert not {row["effective_import"] for row in old_sid} & captures
    assert all(key in existing for key in signed_inventory(old_sid))
    return existing | planned, controls, preexisting_cost, old_sid


def main():
    plan = load(HERE / "plan.json")
    receipt = load(RESULTS / "ld-debian-bookworm-release-preflight.json")
    public_scope(plan)
    public_scope(receipt)
    assert receipt["plan_sha256"] == PINS[HERE / "plan.json"]
    assert receipt["signed_metadata_identity_passed"]
    assert plan["control_codename"] == "bookworm" and plan["fixed_cached_sid_edge_one_based"] == 5
    inventory, controls, base_cost, old_sid = retained_schedule(
        plan, load(RESULTS / "ld-debian-snapshot-main-source-expansion.json"),
        load(RESULTS / "ld-debian-later-release-only-unconditional.json"), load(NEGATIVE_PLAN),
    )
    rows = receipt["authenticated_bookworm_release_pins"]
    assert len(rows) == 2 and sorted(row["effective_import"] for row in rows) == plan["fixed_effective_archive_endpoints"]
    authority = {name: value["fingerprint"] for name, value in receipt["allowed_debian_authority_key_pins"].items()}
    assert authority == plan["official_allowed_primary_fingerprints"]
    assert all(HEX.fullmatch(pin["sha256"]) for pin in receipt["allowed_debian_authority_key_pins"].values())
    for row in rows:
        assert row["codename"] == "bookworm" and row["requested_import"] == row["effective_import"]
        assert set(signer["primary_fingerprint"] for signer in row["signers"]) == set(authority.values())
        assert datetime.fromisoformat(row["signed_release_date"]).strftime("%Y%m%dT%H%M%SZ") <= row["effective_import"]
        assert HEX.fullmatch(row["inrelease_sha256"]) and HEX.fullmatch(row["verified_content_sha256"])
    assert rows[0]["inrelease_sha256"] == rows[1]["inrelease_sha256"]
    assert rows[0]["indexes"] == rows[1]["indexes"]
    assert not fingerprints(rows[0]) & controls
    assert receipt["bookworm_retained_control_identity_collisions"] == 0
    assert receipt["retained_control_metadata_identities_checked"] == len(controls)
    assert receipt["fixed_sid_endpoint_metadata"] == [
        {field: row[field] for field in ("effective_import", "signed_release_date", "inrelease_sha256")}
        for row in old_sid
    ]
    candidate = signed_inventory(rows)
    new = {key: size for key, size in candidate.items() if key not in inventory}
    cost = receipt["exact_signed_index_cost_on_identity_pass"]
    assert len(new) == cost["new_bookworm_distinct_signed_index_objects"] == 2
    exact = sum(new.values())
    assert exact == cost["marginal_bookworm_index_bytes"] == 18287080
    assert cost["marginal_cached_sid_index_bytes"] == 0 and base_cost == 174979840
    assert base_cost + exact == cost["total_new_signed_index_bytes_if_next_requested"]
    assert cost["remaining_original_cap_after_proposed_index_fetch_bytes"] == 106393260 - exact
    assert cost["remaining_description_charged_cap_after_proposed_index_fetch_bytes"] == 91470160 - exact
    assert cost["under_both_marginal_caps"] and not receipt["gates"]["scope_fallback_used"]
    transfer = receipt["signed_metadata_transfer"]
    assert transfer["request_count"] == len(transfer["request_accounting"]) == 4
    assert Counter(row["kind"] for row in transfer["request_accounting"]) == transfer["requests_by_kind"]
    assert transfer["http_response_header_and_body_bytes"] == sum(
        entry["header_bytes"] + entry["body_bytes"] for entry in transfer["request_accounting"]
    ) <= plan["http_header_and_body_cap_bytes"] == 1000000
    assert transfer["index_catalog_download_bytes"] == receipt["official_source_data_index_download_bytes"] == 0
    print(json.dumps({
        "protocol": "kam-debian-bookworm-release-preflight-public-verification-v1",
        "immutable_plan_and_receipts_verified": True,
        "retained_schedule_identity_and_cost_reproduced": True,
        "metadata_identity_gate_passed": True,
        "bookworm_marginal_signed_index_bytes": exact,
        "actual_release_and_key_transfer_bytes": transfer["http_response_header_and_body_bytes"],
        "index_catalog_download_bytes": 0,
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
