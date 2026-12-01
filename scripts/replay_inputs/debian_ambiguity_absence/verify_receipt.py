#!/usr/bin/env python3
"""Verify the aggregate Debian ambiguity and absence package without source catalogs."""

from hashlib import sha256
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results/general_benchmarks_evidence_loss"
PREFIX = "ld-debian-ambiguity-absence-development-"
SUMMARY_SHA = "1df6944b42f835354fbb1c6620007cc501a6c4175186ed26611c9c2795443378"
REPLAY_SHA = "a580f723c68f7ac1c2e6d26fe4b9d3c24eb226ab54f2f379be0c4a50c2f4f2e1"


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def aggregate(name, pin):
    path = RESULTS / f"{PREFIX}{name}.json"
    assert fingerprint(path) == pin
    return json.loads(path.read_bytes())


def verify_reuse(section):
    assert section["rows"] == sum(section["per_block"])
    assert len(section["per_block"]) == 4
    for field in ("cue", "normalized_cue", "binary_package", "exact_source_name", "coalesced_family"):
        recorded = section[field]
        hist = recorded["block_count_histogram"]
        assert set(hist) <= {"1", "2", "3", "4"}
        assert recorded["distinct"] == sum(hist.values())
    for field in ("cue", "normalized_cue"):
        weighted = sum(int(key) * count for key,count in section[field]["block_count_histogram"].items())
        assert weighted <= section["rows"]


def verify():
    result = aggregate("summary", SUMMARY_SHA)
    replay = aggregate("replay", REPLAY_SHA)
    assert result["source_sha256"] == fingerprint(HERE / "audit.py")
    assert result["protocol_sha256"] == fingerprint(HERE / "protocol.json")
    assert result["development_only"] and result["new_downloads"] == result["fit_or_evaluation_indexes_opened"] == 0
    assert result["binary_presence_rechecked_with_independent_parser"] and result["selected_index_files_digest_verified"] == 14
    plan = json.loads((HERE / "protocol.json").read_bytes())
    assert result["protocol"] == plan["protocol"]
    assert result["signed_budget_sha256"] == plan["signed_budget_sha256"]
    assert result["fetch_ledger_sha256"] == plan["fetch_ledger_sha256"]
    classes = result["per_class"]
    assert set(classes) == set(plan["classes"])
    for group in classes.values():
        verify_reuse(group["core"])
        verify_reuse(group["strict"])
        assert all(a >= b for a,b in zip(group["core"]["per_block"], group["strict"]["per_block"]))
    assert classes["duplicate_synopsis"]["strict"]["rows"] == 53
    assert classes["provides_collision"]["strict"]["rows"] == 43
    absence = classes["alternate_typed_absence"]
    assert absence["strict"]["rows"] == 984
    for count, core in zip(absence["supporting_flags_per_block"], absence["core"]["per_block"]):
        assert core + count["raw_alt_amd64_present_either_date_excluded"] == count["stable_present_sid_addresses"]
    expected_rows = sum(group["strict"]["rows"] for group in classes.values())
    assert result["strict_joint_dependency"] == {"connected_components": 1, "largest_row_count": expected_rows}
    assert replay["original_receipt_exact_byte_match"] and replay["original_receipt_sha256"] == SUMMARY_SHA
    sublanes = replay["descriptive_sublanes"]
    for group in sublanes.values():
        verify_reuse(group)
    assert sublanes["all_full_members_literally_unversioned_strict"]["rows"] == 39
    assert sublanes["strict_exact_absence_plus_no_family_in_alternate_Sources"]["rows"] == 243
    witness = result["witness"]
    assert len(witness["all_disjoint_capture_pairs"]) == 3
    best = witness["all_disjoint_capture_pairs"][witness["best_pair_index"]]
    assert best["minimum_per_block_class_cell"] == 5 and best["total"] == 54
    for row in witness["all_disjoint_capture_pairs"]:
        all_cases = [n for blocks in row["per_class"].values() for n in blocks]
        assert sum(all_cases) == row["total"] == row["verified_distinct_cues"]
        assert min(all_cases) == row["minimum_per_block_class_cell"]
        assert row["verified_distinct_packages"] == row["verified_distinct_coalesced_families"]
        assert max(row["per_class_group_count_upper_bound_across_pair"][name] for name in ("duplicate_synopsis", "provides_collision")) < 24
    assert all(len(seq) == 5 for code in replay["signed_envelope_and_index_ordinal_sequences"].values() for seq in code.values())
    assert sum(row["alternate_signed_envelopes_and_index_bytes_disjoint"] for row in replay["alternate_bytes_disjoint_by_capture_pair"]) == 2
    assert witness["prospective_development_capacity_gate"] is replay["registered_development_capacity_gate"] is False
    assert result["future_independent_evaluation_roster_certified"] is False


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Verification requires active assertions.")
    verify()
    print("Verified development-only aggregate, literal-membership subtotals, and registered capacity failure.")
