#!/usr/bin/env python3
"""Verify the public balanced-store dense result and rank custody."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULT=ROOT.parents[2]/"results/general_benchmarks_evidence_loss/ld-debian-balanced-store-dense-scout.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    release=read(ROOT/"publication-manifest.json")
    assert release["byte_exact_scorer_readback"] and digest(RESULT)==release["aggregate_sha256"]
    for name,pin in release["archived_source_sha256"].items():
        assert digest(ROOT/name)==pin
    o=read(RESULT)
    execution=read(ROOT/"execution-lock.json")
    seal=read(ROOT/"rank-seal.json")
    fixed=read(ROOT/"cpu-fixture-receipt.json")
    prior=read(ROOT/"execution-verification.json")
    assert prior["verified"] and prior["byte_exact_scorer_readback"] and prior["aggregate_sha256"]==digest(RESULT)
    assert o["rank_and_timing_sha256"]==prior["rank_sha256"]==seal["raw_rank_and_timing_sha256"]
    assert execution["registered_comparison_sha256"]==seal["comparison_design_sha256"]==o["comparison_design_sha256"]==digest(ROOT/"balanced-dense-run-lock.json")
    assert seal["execution_lock_sha256"]==o["execution_lock_sha256"]==digest(ROOT/"execution-lock.json")
    assert execution["runner_sha256"]==digest(ROOT/"run_balanced_dense.py") and seal["no_scorer_labels_read"]
    assert execution["cpu_fixture_receipt_sha256"]==digest(ROOT/"cpu-fixture-receipt.json")
    assert fixed["generated_cpu_balanced_and_fusion_fixtures_passed"] and not fixed["scorer_labels_accessed"]
    assert o["existing_lexical_top128_and_invariant_lists_replayed"]==fixed["historical_lexical_top128_matching_requests"]==724
    for name,n in (("discovery",81),("late_role_purged",80)):
        assert o["cases_by_block"][name]==o["exact_typed_opposing_pair_parity"][name]==n
        assert o["exact_typed_stable_unchanged_parity"][name]==20
        tab=o["ranked_support"][name]
        for arm in execution["invariance_arms"]:
            assert tab[arm]["1"]["both_roles_both_dates"]==0
        for method in ("dense","hybrid"):
            pair=o["primary_paired_outcomes"][name][method+"_vs_lexical"]
            assert sum(pair.values())==n
            assert pair.get("both",0)+pair.get("model_only",0)==tab[method]["1"]["both_roles_both_dates"]
            assert pair.get("both",0)+pair.get("lexical_only",0)==tab["lexical"]["1"]["both_roles_both_dates"]
            shift=100*(pair.get("model_only",0)-pair.get("lexical_only",0))/n
            assert isclose(shift,o["primary_delta_percentage_points_vs_metadata_lexical"][method][name])
    for name,delta in o["primary_delta_percentage_points_vs_metadata_lexical"].items():
        assert isclose(delta["late_role_purged"]-delta["discovery"],o["late_minus_discovery_primary_delta_percentage_points"][name])
    print("Balanced dense and hybrid public artifact, custody and paired arithmetic verified.")


if __name__=="__main__":
    assert __debug__
    main()
