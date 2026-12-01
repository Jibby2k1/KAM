#!/usr/bin/env python3
"""Verify paired dense result provenance and arithmetic without printing raw rows."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    result=ROOT/"balanced-dense-aggregate.json"
    out=read(result)
    assert digest(result)==digest(ROOT/"balanced-dense-score-readback.json")
    compare=digest(ROOT/"balanced-dense-run-lock.json")
    execution=ROOT/"execution-lock.json"
    manifest=read(execution)
    seal=read(ROOT/"rank-seal.json")
    fixture=read(ROOT/"cpu-fixture-receipt.json")
    assert out["comparison_design_sha256"]==manifest["registered_comparison_sha256"]==seal["comparison_design_sha256"]==compare
    assert out["execution_lock_sha256"]==seal["execution_lock_sha256"]==digest(execution)
    assert manifest["runner_sha256"]==digest(ROOT/"run_balanced_dense.py")
    assert manifest["cpu_fixture_receipt_sha256"]==digest(ROOT/"cpu-fixture-receipt.json")
    assert out["rank_and_timing_sha256"]==seal["raw_rank_and_timing_sha256"]==digest(ROOT/"restricted/ranks.json.gz")
    assert seal["no_scorer_labels_read"]
    assert out["existing_lexical_top128_and_invariant_lists_replayed"]==fixture["historical_lexical_top128_matching_requests"]==724
    assert fixture["generated_cpu_balanced_and_fusion_fixtures_passed"] and not fixture["scorer_labels_accessed"]
    for block,n in (("discovery",81),("late_role_purged",80)):
        assert out["cases_by_block"][block]==out["exact_typed_opposing_pair_parity"][block]==n
        assert out["exact_typed_stable_unchanged_parity"][block]==20
        data=out["ranked_support"][block]
        for name in manifest["invariance_arms"]:
            assert data[name]["1"]["both_roles_both_dates"]==0
        for method in manifest["scoring_arms"]:
            seq=[data[method][str(k)]["both_roles_both_dates"] for k in manifest["depths"]]
            assert seq==sorted(seq)
            assert all(0<=step<=n for step in seq)
        for method in ("dense","hybrid"):
            prior=out["primary_paired_outcomes"][block][method+"_vs_lexical"]
            assert sum(prior.values())==n
            assert data[method]["1"]["both_roles_both_dates"]==prior.get("model_only",0)+prior.get("both",0)
            assert data["lexical"]["1"]["both_roles_both_dates"]==prior.get("lexical_only",0)+prior.get("both",0)
            expected=100*(prior.get("model_only",0)-prior.get("lexical_only",0))/n
            assert isclose(out["primary_delta_percentage_points_vs_metadata_lexical"][method][block],expected)
    for name,report in out["primary_delta_percentage_points_vs_metadata_lexical"].items():
        assert isclose(report["late_role_purged"]-report["discovery"],
                       out["late_minus_discovery_primary_delta_percentage_points"][name])
    print(json.dumps({"aggregate_sha256":digest(result),"rank_sha256":seal["raw_rank_and_timing_sha256"],
                      "verified":True,"byte_exact_scorer_readback":True},sort_keys=True))


if __name__=="__main__":
    assert __debug__
    main()
