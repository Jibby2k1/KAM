#!/usr/bin/env python3
"""Verify the published discovery-selected cascade and fixed-policy influence audit."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT.parents[2]/"results/general_benchmarks_evidence_loss"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    manifest=read(ROOT/"publication-manifest.json")
    assert manifest["byte_exact_readback_for_both"]
    for field,location in (("archived_file_sha256",ROOT),("released_aggregate_sha256",RESULTS)):
        for name,pin in manifest[field].items():
            assert digest(location/name)==pin
    result=RESULTS/"ld-debian-balanced-lexical-gtr-cascade.json"
    aggregate=read(result)
    cluster=read(RESULTS/"ld-debian-balanced-lexical-gtr-cascade-component-sensitivity.json")
    prep=read(ROOT/"preparation-receipt.json")
    lock=read(ROOT/"run-lock.json")
    choose=read(ROOT/"early-selection.json")
    assert aggregate["run_lock_sha256"]==prep["run_lock_sha256"]==choose["run_lock_sha256"]==digest(ROOT/"run-lock.json")
    assert lock["source_sha256"]==digest(ROOT/"cascade.py")
    assert cluster["code_sha256"]==digest(ROOT/"cluster_sensitivity.py")
    assert choose["preparation_receipt_sha256"]==digest(ROOT/"preparation-receipt.json")
    assert aggregate["early_only_threshold_selection_sha256"]==cluster["frozen_selection_sha256"]==digest(ROOT/"early-selection.json")
    assert cluster["parent_aggregate_sha256"]==digest(result)
    assert choose["positive_label_blocks_opened"]==["discovery"]
    assert aggregate["lexical_top128_exact_match_count"]==prep["lexical_top128_exact_match_count"]==724
    assert aggregate["new_gpu_or_model_calls"]==aggregate["new_source_or_natural_evaluation_access"]==0
    all_reports=aggregate["frontier_for_early_frozen_budget_choices"]
    for percent,reported in all_reports.items():
        frozen=choose["choice_by_discovery_dense_budget_percentage"][percent]
        early=reported["discovery"]
        assert early["strict_both_roles_both_dates"]==frozen["early_strict_pairs"]
        assert early["dense_calls"]==frozen["early_dense_calls"]
        assert reported["locked_rule"]==frozen["rule"]
        assert early["dense_calls"]*100<=int(percent)*early["role_calls"]
        later=reported["later_descriptive"]
        assert isclose(100*later["dense_calls"]/later["role_calls"],later["role_call_percent"])
        for compared in later["comparisons"].values():
            counts=compared["contingency"]
            assert sum(counts.values())==later["paired_cases"]
            assert isclose(100*(counts.get("cascade_only",0)-counts.get("reference_only",0))/later["paired_cases"],
                           compared["percentage_point_change"])
    later=all_reports["50"]["later_descriptive"]
    controls=aggregate["registered_later_half_budget_gate"]
    assert controls["call_cap_met"]==(2*later["dense_calls"]<=later["role_calls"])
    assert controls["within_five_points_all_gtr"]==(100*(later["strict_both_roles_both_dates"]-all_reports["100"]["later_descriptive"]["strict_both_roles_both_dates"])>=-5*later["paired_cases"])
    assert controls["overall_pass"]==(controls["call_cap_met"] and controls["within_five_points_all_gtr"])
    groups=cluster["registered_component_size_histogram"]
    assert sum(groups.values())==21 and sum(int(k)*n for k,n in groups.items())==80
    severe=cluster["largest_component_only"]
    rest=cluster["excluding_largest_component"]
    all_rows=cluster["overall_later_block"]
    assert severe["pairs"]==46 and rest["pairs"]==34
    assert severe["cascade_correct"]+rest["cascade_correct"]==all_rows["cascade_correct"]==later["strict_both_roles_both_dates"]
    assert severe["dense_correct"]+rest["dense_correct"]==all_rows["dense_correct"]==all_reports["100"]["later_descriptive"]["strict_both_roles_both_dates"]
    assert severe["dense_calls"]+rest["dense_calls"]==all_rows["dense_calls"]==later["dense_calls"]
    print("Published cascade threshold choice, locked later outcomes and component sensitivity verified.")


if __name__=="__main__":
    assert __debug__
    main()
