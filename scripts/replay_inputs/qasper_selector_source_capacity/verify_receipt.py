#!/usr/bin/env python3
"""Verify the archived QASPER capacity arithmetic from aggregate counts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULT = REPO / "results/general_benchmarks_evidence_loss/qasper-selector-source-capacity.json"
RESULT_SHA = "94f544832cf369bb71bf6e4736e463ff1567d426e5e89684318990de6d045303"
RUNNER_SHA = "2c6ea7ec357f9b4c5baceec721141120be7f88e9571240734ab386f299d33e61"


def verify():
    raw = RESULT.read_bytes()
    assert sha256(raw).hexdigest() == RESULT_SHA
    assert sha256((HERE / "inventory.py").read_bytes()).hexdigest() == RUNNER_SHA
    result = json.loads(raw)
    assert result["protocol"] == "kam-qasper-gate-metadata-exclusion-inventory-v1"
    panel_counts = result["public_roster_counts"]
    assert set(panel_counts.values()) == {384, 160, 96, 56, 112}
    assert len(panel_counts) == 6 and sum(panel_counts.values()) == 968
    assert result["known_reserved_articles_after_sufficiency"] == result["historical_sufficiency_prior_distinct_exclusions"] + sum(
        size for phase,size in panel_counts.items() if phase.startswith("sufficiency_")) == 1363
    identity = result["identity_disjointness_checks"]
    assert len(identity) == 4 and all(row == {"distinct_in_public_union":968,"maximum_cross_group_overlap":0} for row in identity.values())
    assert len(result["derived_manifest_paper_overlap"]) == 5
    assert all(row["outside_public_union"] == 0 for row in result["derived_manifest_paper_overlap"].values())
    limits = result["unused_upper_bounds_conditional_on_old_edit_gate"]
    assert set(limits) == {"dev","train","test"}
    by_crop = {crop:0 for crop in ("full","cropped")}
    for rows in limits.values():
        assert set(rows) == set(by_crop)
        for crop, row in rows.items():
            remaining = row["historic_paired_candidates"] - row["used_known_paired_candidates"]
            assert remaining == row["remaining_prior_exact_pair_upper_bound"] >= 0
            assert row["native_null_candidate_upper_bound_in_existing_census"] == 0
            by_crop[crop] += remaining
    assert by_crop["full"] == result["full_exact_old_edit_rule_max_remaining"] == 27
    assert sum(by_crop.values()) == result["allow_crop_exact_old_edit_rule_max_remaining"] == 42
    quota = result["minimum_article_groups_required"]
    donors = result["minimum_two_donor_pairs_required"]
    assert quota["total"] == quota["calibration"]+quota["evaluation"] == 56
    assert donors == {key:2*value for key,value in quota.items()}
    assert sum(by_crop.values()) < quota["total"] and result["prior_exact_edit_eligibility_cannot_fill_required_total"]
    assert result["excluded_private_answer_query_and_decoder_outcomes"]
    assert result["eligible_two_donor_groups_certified_from_public_metadata"] is False
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute",action="store_true",help="recompute from existing public metadata manifests")
    options = parser.parse_args()
    if not __debug__:
        parser.error("Verification requires active assertions.")
    record = verify()
    if options.recompute:
        from inventory import inventory

        assert inventory(REPO) == record
        print("Recomputed the archived counts from checked-in public metadata manifests.")
    else:
        print("Verified the aggregate-only roster bound and the prior-rule capacity stop.")
