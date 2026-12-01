#!/usr/bin/env python3
"""Check safe HealthVer source pin, exact count replay and ordered geometry assumptions."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULT=ROOT.parents[2]/"results/general_benchmarks_evidence_loss/ld-healthver-train-source-geometry.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    public=read(ROOT/"publication-manifest.json")
    assert public["byte_exact_count_readback"] and digest(RESULT)==public["published_aggregate_sha256"]
    for name,value in public["archived_file_sha256"].items():
        assert digest(ROOT/name)==value
    a=read(RESULT)
    lock=read(ROOT/"lock.json")
    assert a["lock_sha256"]==digest(ROOT/"lock.json")
    assert lock["script_sha256"]==digest(ROOT/"census.py") and lock["protocol_sha256"]==digest(ROOT/"protocol.json")
    assert a["training_file"]["sha256"]==lock["source_sha256"]
    assert a["training_file"]["bytes"]==lock["source_length_bytes"]==4303261
    assert a["published_label_counts_exactly_replayed"]==lock["published_class_histogram"]=={"NEUTRAL":4397,"REFUTES":2411,"SUPPORTS":3782}
    exact=a["normalized_exact_relationships"]
    assert exact["unique_normalized_claim_evidence_pairs"]+exact["rows_above_unique_normalized_pairs"]==10590
    assert exact["normalized_pairs_with_conflicting_labels"]==0
    for group,record in a["graph_coverage"].items():
        components=record["component_size_histogram"]
        assert sum(components.values())==record["component_count"]
        assert sum(int(k)*v for k,v in components.items())==exact["unique_normalized_claim_evidence_pairs"]
        assert record["largest_component_size"]==max(map(int,components))
    order=("any_width","same_original_word_band","at_most_four_word_difference","exact_original_word_count")
    previous=float("inf")
    for policy in order:
        val=a["geometry"][policy]
        n=val["matched_claims_support_refute_and_two_distinct_neutrals"]
        assert n<=previous and n<=val["matched_claims_support_and_refute"]
        previous=n
        total=val["family_capacity"]["claim_evidence_reported_topic_question"]["paired_support_refute_neutral_component_count"]
        assert total<=n
    assert not a["native_report_identifier_field_available"] and not a["native_evidence_offset_field_available"]
    assert not a["source_independent_families_certified"]
    assert a["publisher_test_or_development_opened"]==a["model_or_review_activity"]==0
    print("HealthVer training-only source commitment, exact grouping and role-capacity counts verified.")


if __name__=="__main__":
    assert __debug__
    main()
