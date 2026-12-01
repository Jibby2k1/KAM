#!/usr/bin/env python3
"""Check the release-safe writer-store artifact lineage and count scopes."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULT=ROOT.parents[2]/"results/general_benchmarks_evidence_loss/ld-debian-store-local-address-scout.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    manifest=read(ROOT/"publication-manifest.json")
    assert manifest["byte_exact_score_readback"]
    assert digest(RESULT)==manifest["aggregate_sha256"]
    for name,pin in manifest["archive_sha256"].items():
        assert digest(ROOT/name)==pin
    lock=read(ROOT/"run-lock.json")
    prep=read(ROOT/"preparation-receipt.json")
    result=read(RESULT)
    assert result["aggregate_script_sha256"]==lock["script_sha256"]==digest(ROOT/"store_scout.py")
    assert prep["lock_sha256"]==digest(ROOT/"run-lock.json")
    assert prep["writer_membership_fixed"] and prep["candidate_asof_profiles_missing"]=={}
    for name in ("lexical","typed"):
        verify=read(ROOT/(name+"-seal.json"))
        assert verify["preparation_sha256"]==result["prepared_profile_sha256"]==digest(ROOT/"preparation-receipt.json")
        record="sealed_rank_sha256" if name=="lexical" else "sealed_typed_sha256"
        assert verify["bytes_sha256"]==result[record]
    assert result["natural_evaluation_opened"]==result["modeled_source_rev_versions"]==0
    for phase,n in lock["n_by_block"].items():
        row=result["results"][phase]
        assert row["paired_cases"]==row["exact_typed_joint"]==row["exact_verbatim_joint"]==n
        assert sum(row["scoped_width_histogram"].values())==2*n
        for lane in row["body_and_verbatim_ranked_association"].values():
            for methods in lane["counts"].values():
                for depths in methods.values():
                    seq=[depths[str(k)]["joint"] for k in lock["scoring_depths"]]
                    assert seq==sorted(seq) and 0<=seq[0]<=seq[-1]<=n
    print("Verified the published store-local program, seals and paired counts.")


if __name__=="__main__":
    assert __debug__
    main()
