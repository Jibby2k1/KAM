#!/usr/bin/env python3
"""Verify only the published GTR project files and paired union arithmetic."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT.parents[2]/"results/general_benchmarks_evidence_loss"


def get(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    manifest=get(ROOT/"publication-manifest.json")
    for location,key in ((ROOT,"published_source_sha256"),(RESULTS,"published_aggregates_sha256")):
        for name,pin in manifest[key].items():
            assert digest(location/name)==pin
    lock=get(ROOT/"run-lock.json")
    scout=get(RESULTS/"ld-debian-gtr-dense-scout.json")
    union=get(RESULTS/"ld-debian-gtr-candidate-union.json")
    check=get(ROOT/"verification.json")
    assert check["verified"] and check["replayed_aggregate_sha256"]==digest(RESULTS/"ld-debian-gtr-dense-scout.json")
    assert lock["script_sha256"]==digest(ROOT/"dense_scout.py")
    assert scout["lock_sha256"]==digest(ROOT/"run-lock.json")
    assert union["rank_sha256"]==scout["rank_sha256"]==get(ROOT/"rank-seal.json")["sha256"]==check["rank_artifact_sha256"]
    n=union["body_cases"]
    assert n==scout["paired_body_and_verbatim_cases"]==163
    for depth,r in union["depth_per_method"].items():
        total=r["union_recall_counts"]["joint"]
        limits=r["per_request_candidate_count"]
        assert int(depth)<=limits["min"]<=limits["median"]<=limits["max"]<=3*int(depth)
        assert total<=n
        for name,summary in r["vs_each_method"].items():
            assert summary.get("method_only",0)==0
            baseline=scout["recall_counts"]["body"][name][depth]["joint"]
            assert summary["both"]==baseline and summary["both"]+summary["union_only"]==total
            assert sum(summary.values())==n
    print("Published GTR comparisons, lineage, and union arithmetic verified.")


if __name__=="__main__":
    assert __debug__
    main()
