#!/usr/bin/env python3
"""Verify the count-only publication with a generated provenance fixture."""

from datetime import date
import json

from census import Answer, Claim, LABELS, analyze, components, conflict_candidates, parse_date, url_identity
from acquire_train import BASE, protocol, sha256


RESULT = BASE.parents[2] / "results/general_benchmarks_evidence_loss/ld-averitec-train-source-provenance.json"


def read(path):
    return json.loads(path.read_bytes())


def fixture():
    old = date(2021, 5, 11)
    latest = date(2021, 6, 8)
    assert parse_date("11-5-2021") == old
    assert parse_date("31-2-2021") is None
    a, h, timestamp = url_identity("https://web.archive.org/web/20210511000000id_/http://www.example.org/record/?utm_source=unused")
    assert (a, h, timestamp) == ("example.org/record", "example.org", old)
    sources = (
        Answer("sample alpha", "extractive", a, h, timestamp),
        Answer("sample beta", "extractive", "separate.example/report", "separate.example", latest),
    )
    witness = Claim("sample question", LABELS[-1], old, frozenset(), sources, True)
    assert conflict_candidates(witness) == (True, True, False)
    match = Claim("repeat query", LABELS[0], old, frozenset(), sources[:1], True)
    flip = Claim("repeat query", LABELS[1], latest, frozenset(), sources, True)
    assert len(set(components([match, flip]))) == 1
    thresholds = dict.fromkeys((
        "conflict_families_with_distinct_hosts_and_extracts_for_review",
        "conflict_families_with_two_matching_archive_captures_for_review",
        "distinct_date_same_claim_opposite_verdict_families_for_time_study",
    ), 1)
    result = analyze([witness, match, flip], {}, thresholds)
    assert result["same_normalized_claim_distinct_dates"]["shared_source_page"]["pairs"] == 1
    assert result["same_normalized_claim_distinct_dates"]["changed_source_page_set"]["pairs"] == 1
    assert all(result["thresholds"].values())


def main():
    manifest = read(BASE / "publication-manifest.json")
    for name, commitment in manifest["replay_files"].items():
        assert sha256((BASE / name).read_bytes()) == commitment, name
    assert sha256(RESULT.read_bytes()) == manifest["aggregate_sha256"]
    plan, commitment = protocol()
    source = read(BASE / "acquisition-receipt.json")
    result = read(RESULT)
    assert read(BASE / "train-head-receipt.json") == plan["publisher"]["release"]
    assert source["protocol_sha256"] == result["protocol_sha256"] == commitment
    assert source["member_sha256"] == result["member_sha256"]
    assert source["member_bytes"] == plan["publisher"]["release"]["bytes"] == 10184813
    assert source["protected_annotation_members_requested"] == source["evidence_pages_requested"] == 0
    assert result["schema_amendment_sha256"] == sha256((BASE / "schema-amendment.json").read_bytes())
    assert result["schema_amendment_sha256"] == read(BASE / "schema-amendment-lock.json")["amendment_sha256"]
    counts = result["counts"]
    assert sum(v["rows"] for v in counts["verdicts"].values()) == counts["training_rows"] == 3068
    assert counts["same_normalized_claim_distinct_dates"]["all"]["components"] == 1
    conflict = counts["conflict_verdict_structural_candidates"]
    assert conflict["distinct_extractive_text_and_origin_page_hosts"]["components"] == 66
    assert conflict["also_two_matching_archive_captures"]["components"] == 53
    assert conflict["also_two_matching_archive_captures"]["components_with_host_grouping"] == 2
    assert conflict["also_two_captures_by_claim_date"]["rows"] == 0
    assert counts["thresholds"] == {
        "conflict_cached_volume": True, "conflict_candidate_volume": True, "temporal_same_claim_volume": False,
    }
    fixture()
    print("AVeriTeC training source, structural capacity and temporal gate verified.")


if __name__ == "__main__":
    main()
