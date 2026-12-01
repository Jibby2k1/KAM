#!/usr/bin/env python3
"""Verify the archived store topology experiment and its separate frozen design."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULT=ROOT.parents[2]/"results/general_benchmarks_evidence_loss/ld-debian-store-membership-diagnostic.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    manifest=read(ROOT/"publication-manifest.json")
    assert manifest["byte_exact_score_readback"] and digest(RESULT)==manifest["aggregate_sha256"]
    for name,pin in manifest["source_artifacts_sha256"].items():
        assert digest(ROOT/name)==pin
    result=read(RESULT)
    lock=read(ROOT/"run-lock.json")
    seal=read(ROOT/"rank-seal.json")
    dense=read(ROOT/"prospective-dense-run-lock.json")
    assert result["lock_sha256"]==seal["lock_sha256"]==digest(ROOT/"run-lock.json")
    assert lock["source_sha256"]==digest(ROOT/"diagnose_store.py")
    assert result["rank_sha256"]==seal["ranks_sha256"]
    assert result["new_gpu_or_model_calls"]==result["new_acquisition_or_natural_evaluation"]==0
    assert result["prior_full_corpus_dense_vectors_persisted"] is False
    assert dense["source_pins"]["frozen_membership_diagnostic_sha256"]==digest(RESULT)
    for label,n,original in (("discovery",163,70),("late_role_purged",190,144)):
        panel=result["blocks"][label]
        assert panel["pairs"]==panel["max_joint_correct_conditional_singleton"]==n
        assert panel["cue_only_observation_fibers"]==original
        for arm in panel["fixed_query_or_blind_membership_ranks"].values():
            for k in lock["depths"]:
                row=arm[str(k)]
                a,b=row["target_both_dates"],row["sham_both_dates"]
                assert row["blind_symmetric_role_assignments_correct"]==a+b
                assert row["blind_symmetric_role_assignments_total"]==2*n
                assert row["any_designated_name_recovered"]==a+b-row["both_designated_names_recovered"]
    budget=result["cached_candidate_profile_budget"]["all"]["interfaces"]
    for profile,values in budget.items():
        assert values["full"]["unique_exact_profile_text"]==dense["full_pool_unique_profile_text"][profile]
        assert values["top_64_lexical"]["unique_exact_profile_text"]==dense["top64_unique_profile_text"][profile]
    print("Store topology, symmetric scorer, profile budget and deferred dense protocol verified.")


if __name__=="__main__":
    assert __debug__
    main()
