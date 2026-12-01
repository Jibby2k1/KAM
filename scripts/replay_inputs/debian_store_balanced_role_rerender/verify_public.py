#!/usr/bin/env python3
"""Verify the published balanced role replay and structural zero controls."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULT=ROOT.parents[2]/"results/general_benchmarks_evidence_loss/ld-debian-store-balanced-role-rerender.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    manifest=read(ROOT/"publication-manifest.json")
    assert manifest["exact_score_replay"] and digest(RESULT)==manifest["aggregate_sha256"]
    for name,pin in manifest["archived_source_sha256"].items():
        assert digest(ROOT/name)==pin
    aggregate=read(RESULT)
    lock,gate,prep,rank,typed=map(lambda name:read(ROOT/name),("run-lock.json","source-gate.json","preparation-receipt.json","lexical-seal.json","typed-seal.json"))
    assert aggregate["lock_sha256"]==gate["lock_sha256"]==prep["lock_sha256"]==rank["lock_sha256"]==typed["lock_sha256"]==digest(ROOT/"run-lock.json")
    assert aggregate["rank_sha256"]==rank["bytes_sha256"] and aggregate["typed_sha256"]==typed["bytes_sha256"]
    assert aggregate["source_gate_sha256"]==prep["source_gate_sha256"]==digest(ROOT/"source-gate.json")
    assert rank["preparation_sha256"]==typed["preparation_sha256"]==digest(ROOT/"preparation-receipt.json")
    assert lock["code_sha256"]==digest(ROOT/"balanced_rerender.py")
    assert gate["source_support_gate_pass"] and gate["qualification_before_rank"]
    assert aggregate["natural_evaluation_or_new_source_downloads"]==0 and not aggregate["dense_profiling_executed"]
    assert prep["common_store_order_frozen"] and prep["opposing_labels_not_visible_to_ranker"]
    for block,n in (("discovery",81),("late_role_purged",80)):
        row=aggregate["blocks"][block]
        assert row["opposing_pairs"]==gate["block_counts"][block]["balanced_opposing_pairs"]==n
        assert row["typed_controls"]["exact_typed_pair_parity"]==n
        assert row["typed_controls"]["exact_typed_unchanged_parity"]==gate["block_counts"][block]["stable_direct_controls"]==20
        for arm,depths in row["paired_retrieval"].items():
            preceding=0
            for depth in lock["depths"]:
                events=depths[str(depth)]
                a,b,c=events["first_both_dates"],events["opposing_both_dates"],events["both_roles_both_dates"]
                assert preceding<=c<=min(a,b)<=n and a+b-c<=n
                assert events["balanced_individual_role_hits"]==a+b
                assert 0<=events.get("unchanged_direct_both_dates",0)<=20
                if depth==1 and not arm.startswith("authored_"):
                    assert c==0
                preceding=c
    print("Balanced CPU archive, paired scope, exact typed and cue-invariant controls verified.")


if __name__=="__main__":
    assert __debug__
    main()
