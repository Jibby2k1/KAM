#!/usr/bin/env python3
"""Verify late replication custody, source merge invariants and paired arithmetic."""
from hashlib import sha256
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/"debian_metadata_last_pair"


def load(root,name):
    return json.loads((root/name).read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    lock=load(ROOT,"run-lock.json")
    score=load(ROOT,"aggregate-receipt.json")
    prep=load(ROOT,"preparation-receipt.json")
    seal=load(ROOT,"rank-seal.json")
    old=load(OLD,"run-lock.json")
    repair=lock.pop("identical_projection_merge")
    assert lock==old and repair["rank_recipe_and_measurements_unchanged"]
    for filename,pin in repair["original_signed_development_files_or_receipts"].items():
        assert digest(OLD/filename)==pin
    assert repair["merge_script_sha256"]==digest(ROOT/"replay_merge.py")
    assert score["lock_sha256"]==seal["lock_sha256"]==prep["lock_sha256"]==digest(ROOT/"run-lock.json")
    assert score["rank_sha256"]==seal["rank_sha256"]==digest(ROOT/"restricted/ranks.json.gz")
    assert score["source_qualification_sha256"]==prep["source_qualification_sha256"]==digest(ROOT/"source-qualification.json")
    assert score["authenticated_acquisition_sha256"]==digest(ROOT/"acquisition-receipt.json")
    assert digest(ROOT/"aggregate-receipt.json")==digest(ROOT/"independent-score-readback.json")
    assert score["verified_compressed_translation_bytes"]==14913404
    assert score["natural_evaluation_opened"]==score["models_trained"]==0
    cohorts=score["role_family_filters"]
    assert cohorts["capture_endpoints_disjoint"] and cohorts["shared_role_families_after_purge"]==0
    assert cohorts["late_source_alternate_cases"]-cohorts["late_source_alternates_excluded_sharing_any_family"]==190
    assert [x["retained_fields"]["verified_identical_stanzas_collapsed"] for x in score["candidate_profile_counts"]]==[13,17]
    for label,n in [("all_role_purged",190),("strict_registered_role_family_witness",36)]:
        cohort=score[label]
        assert cohort["pairs"]==n
        for lane in cohort["metrics"].values():
            for arm in lane.values():
                previous=[0,0]
                for depth in ("16","32","64","128"):
                    records=arm[depth]
                    cells=records["paired"]
                    assert sum(cells.values())==n
                    for i,interface in enumerate(("synopsis","metadata")):
                        hits=records[interface]
                        assert previous[i]<=hits["joint"]<=min(hits["early"],hits["late"])<=n
                        previous[i]=hits["joint"]
                    assert records["synopsis"]["joint"]==cells.get("both",0)+cells.get("loss",0)
                    assert records["metadata"]["joint"]==cells.get("both",0)+cells.get("rescue",0)
    print(json.dumps({"verified":True,"aggregate_sha256":digest(ROOT/"aggregate-receipt.json"),
                      "rank_sha256":score["rank_sha256"],"original_lock_preserved":True},sort_keys=True))


if __name__=="__main__":
    assert __debug__
    main()
