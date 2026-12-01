#!/usr/bin/env python3
"""Verify the original GTR comparison's two dependence-sensitive aggregates."""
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
    summary_file=RESULTS/"ld-debian-balanced-gtr-family-influence.json"
    archive=read(ROOT/"publication-manifest.json")
    assert archive["byte_exact_repeat"] and digest(summary_file)==archive["aggregate_sha256"]
    score=read(summary_file)
    assert score["analysis_sha256"]==archive["analysis_source_sha256"]==digest(ROOT/"family_influence.py")
    assert score["observed_dense_aggregate_sha256"]==digest(RESULTS/"ld-debian-balanced-store-dense-scout.json")
    assert all(x==0 for x in score["cross_block_candidate_assessment_overlap"].values())
    assert score["new_labels_gpu_or_source_access"]==score["threshold_selection_or_retuning"]==0
    for block,n,largest in (("discovery",81,72),("late_role_purged",80,46)):
        entry=score["blocks"][block]
        root=entry["strict_four_decisions"]
        assert root["pairs"]==n and sum(root["paired_contingency"].values())==n
        for label,b in entry.items():
            if label=="strict_four_decisions":
                continue
            freq=b["component_size_histogram"]
            assert sum(freq.values())==b["component_count"]
            assert sum(int(k)*v for k,v in freq.items())==n
            assert b["maximum_component_size"]==max(map(int,freq))==largest
            pair,=b["largest_component_removal_each_if_tied"]
            keep=pair["excluding_largest_component"]
            dropped=pair["largest_component_only"]
            assert keep["pairs"]+dropped["pairs"]==n
            assert keep["pairs"]==n-largest
            for field in ("dense_correct","lexical_correct"):
                assert root[field]==keep[field]+dropped[field]
            assert isclose(100*(keep["dense_correct"]-keep["lexical_correct"])/keep["pairs"],keep["dense_vs_lexical_pp"])
    a=score["blocks"]
    assert isclose(a["late_role_purged"]["strict_four_decisions"]["dense_vs_lexical_pp"]-
                   a["discovery"]["strict_four_decisions"]["dense_vs_lexical_pp"],score["later_minus_discovery_descriptive_differential_pp"])
    print("Verified original GTR outcomes, block-specific role dependence, and component influence.")


if __name__=="__main__":
    assert __debug__
    main()
