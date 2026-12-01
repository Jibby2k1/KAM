"""Check count-only lead feasibility, source pins and budget offline."""

import argparse
from pathlib import Path
import re

from lead_replay import COUNT_FIELDS, HERE, PROTOCOL, STATES, contract, digest, gate, load, sources


def verify(repo, result_path):
    plan = contract()
    src, policy = plan["source_replay"], plan["pacing"]
    sources(repo, src)
    start_path = HERE / "started.json"
    start, result = load(start_path), load(result_path)
    assert set(start) == {
        "body_attempts_before_freeze", "metadata_discovery_attempts", "planned_revisions",
        "planned_wikitext_utf8_bytes", "protocol_sha256", "runner_sha256", "started_at_utc",
        "study", "verified_pair_commitment_before_retrieval",
    }
    assert set(result) == {
        "body_attempts", "body_response_bytes", "candidate_any_membership_change_gate", "candidate_exact_one_two_gate",
        "cohorts", "complete_exact_source_acquisition", "metadata_discovery_attempts", "previous_named_group_result_sha256",
        "protocol_sha256", "publisher_declared_utf8_bytes_planned", "raw_text_or_excerpt_files_written",
        "replayed_exact_endpoint_pair_sha256", "requested_editor_fields", "scope", "start_receipt_sha256", "stop_code",
        "study", "unique_revisions_planned", "unique_revisions_verified", "verified_utf8_bytes",
    }
    assert start["study"] == result["study"] == plan["study"]
    assert start["protocol_sha256"] == result["protocol_sha256"] == PROTOCOL
    assert start["runner_sha256"] == digest(HERE / "lead_replay.py")
    assert result["start_receipt_sha256"] == digest(start_path)
    assert result["previous_named_group_result_sha256"] == src["previous_named_group_result_sha256"]
    assert result["replayed_exact_endpoint_pair_sha256"] == start["verified_pair_commitment_before_retrieval"] == src["endpoint_pair_sha256"]
    assert start["body_attempts_before_freeze"] == start["metadata_discovery_attempts"] == 0
    assert result["metadata_discovery_attempts"] == result["requested_editor_fields"] == result["raw_text_or_excerpt_files_written"] == 0
    assert result["unique_revisions_planned"] == start["planned_revisions"] == src["exact_unique_revision_bodies"] == 20
    assert result["publisher_declared_utf8_bytes_planned"] == start["planned_wikitext_utf8_bytes"] == src["exact_publisher_declared_utf8_bytes"]
    assert 0 <= result["verified_utf8_bytes"] <= start["planned_wikitext_utf8_bytes"] <= policy["cap_raw_verified_wikitext_bytes"]
    assert 0 <= result["unique_revisions_verified"] <= result["body_attempts"] <= start["planned_revisions"]
    size = result["body_response_bytes"]
    assert set(size) == {"wire_body_bytes", "decoded_body_bytes"}
    assert 0 <= size["wire_body_bytes"] <= policy["cap_total_wire_body_bytes"]
    assert 0 <= size["decoded_body_bytes"] <= policy["cap_total_decoded_json_bytes"]
    stop = result["stop_code"]
    assert stop is None or re.fullmatch(r"(?:[a-z][a-z_]+|http_[1-5][0-9]{2})", stop)
    complete = (stop is None and result["unique_revisions_verified"] == result["unique_revisions_planned"])
    assert result["complete_exact_source_acquisition"] == complete
    if complete:
        assert result["verified_utf8_bytes"] == result["publisher_declared_utf8_bytes_planned"]
    counts = result["cohorts"]
    assert set(counts) == {"early", "late"}
    for arm in counts.values():
        assert set(arm) == set(COUNT_FIELDS)
        assert all(type(n) is int and n >= 0 for n in arm.values())
        assert arm["pairs_considered"] == sum(arm[k] for k in STATES) == (6 if complete else 0)
        assert arm["qualified_complete_lists_paired"] == sum(arm[k] for k in STATES[:4])
        assert arm["additions_anchoring_prior_absence"] >= arm["exact_one_to_two"]
        assert arm["removals_anchoring_later_absence"] >= arm["exact_two_to_one"]
    assert result["candidate_exact_one_two_gate"] == gate(counts, complete, False)
    assert result["candidate_any_membership_change_gate"] == gate(counts, complete, True)
    print("Verified exact-source commitments, byte bounds and the registered count-only lead decision.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path)
    p.add_argument("--repo", type=Path, default=HERE.parents[2])
    a = p.parse_args()
    verify(a.repo, a.result)
