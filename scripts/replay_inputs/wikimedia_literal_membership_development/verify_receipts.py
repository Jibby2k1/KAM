"""Verify count-only Wikimedia development receipts offline."""

import argparse
import json
from pathlib import Path
import re

from acquire_and_compare import COUNTERS, HERE, PROTOCOL_SHA256, digest, protocol
from metadata_replay import CHECKS, PRIOR, STUDY


HEX = re.compile(r"[0-9a-f]{64}")


def load(path):
    return json.loads(path.read_bytes())


def verify(result_path, prior_result_path, prior_lock_path):
    prior_result, prior_lock = load(prior_result_path), load(prior_lock_path)
    assert digest(prior_result_path) == PRIOR["result_sha256"]
    assert digest(prior_lock_path) == PRIOR["lock_sha256"]
    prebody_path = HERE / "prebody-seal.json"
    prebody = load(prebody_path)
    meta_start = HERE / "metadata-start.json"
    pre_expect = {
        "attempts_total", "editor_field_requests", "fresh_category_response_sha256", "fresh_endpoint_pairs",
        "fresh_ordered_metadata_pair_sha256", "metadata_runner_sha256", "metadata_start_sha256",
        "prior_category_bytes_equal", "prior_count_fields_equal", "prior_exact_endpoint_identities_archived",
        "prior_group_lock_equal", "prior_group_lock_sha256", "private_endpoint_file_sha256",
        "registered_metadata_replay_gate", "replayed_endpoint_cohorts", "stage_attempts", "stop_code",
        "study", "wikitext_requests",
    }
    assert set(prebody) == pre_expect
    assert prebody["study"] == STUDY
    assert prebody["prior_exact_endpoint_identities_archived"] is False
    assert prebody["editor_field_requests"] == prebody["wikitext_requests"] == 0
    assert prebody["prior_group_lock_sha256"] == PRIOR["lock_sha256"]
    assert prebody["prior_count_fields_equal"] == dict.fromkeys(CHECKS, True)
    assert prebody["registered_metadata_replay_gate"] is True
    assert prebody["prior_group_lock_equal"] is prebody["prior_category_bytes_equal"] is True
    assert prebody["fresh_category_response_sha256"] == prior_lock["category_response_sha256"]
    assert prebody["replayed_endpoint_cohorts"] == prior_result["endpoint_cohorts"]
    assert prebody["stage_attempts"] == prior_result["stage_attempts"] == {"category": 1, "age": 17, "endpoint": 24}
    assert prebody["attempts_total"] == sum(prebody["stage_attempts"].values()) <= 49
    assert prebody["fresh_endpoint_pairs"] == 12 and prebody["stop_code"] is None
    assert all(HEX.fullmatch(prebody[k]) for k in ("fresh_ordered_metadata_pair_sha256", "private_endpoint_file_sha256"))
    assert prebody["metadata_start_sha256"] == digest(meta_start)
    assert prebody["metadata_runner_sha256"] == digest(HERE / "metadata_replay.py")
    meta = load(meta_start)
    assert set(meta) == {"study", "prior_age_metadata", "algorithm_sha256", "started_at_utc"}
    assert meta["study"] == STUDY and meta["prior_age_metadata"] == PRIOR
    assert meta["algorithm_sha256"] == prebody["metadata_runner_sha256"]

    result = load(result_path)
    start_path = HERE / "body-start.json"
    start = load(start_path)
    rules = protocol()
    acquisition = rules["acquisition"]
    assert set(result) == {
        "body_attempts", "body_response_bytes", "body_start_sha256", "candidate_any_membership_change_gate",
        "candidate_exact_one_two_gate", "complete_exact_source_acquisition", "fresh_ordered_metadata_pair_sha256",
        "prebody_replay_sha256", "protocol_sha256", "publisher_declared_bytes_planned", "raw_text_or_excerpt_files_written",
        "requested_editor_fields", "scope", "source_parse_counts", "stop_code", "study", "unique_revisions_planned",
        "unique_revisions_with_verified_public_main_bytes", "verified_utf8_bytes",
    }
    assert set(start) == {
        "content_requests_before_start", "fresh_ordered_metadata_pair_sha256", "generated_fixtures_sha256",
        "parser_source_sha256", "prebody_replay_sha256", "protocol_sha256", "publisher_declared_bytes_planned",
        "retrieval_runner_sha256", "started_at_utc", "study", "unique_revisions_planned",
    }
    assert start["study"] == result["study"] == STUDY
    assert result["scope"] == "Development-only literal authored links within matched named source sections."
    assert start["content_requests_before_start"] == result["raw_text_or_excerpt_files_written"] == result["requested_editor_fields"] == 0
    assert start["protocol_sha256"] == result["protocol_sha256"] == PROTOCOL_SHA256
    assert start["prebody_replay_sha256"] == result["prebody_replay_sha256"] == rules["prebody_replay_sha256"] == digest(prebody_path)
    for key in ("fresh_ordered_metadata_pair_sha256", "publisher_declared_bytes_planned", "unique_revisions_planned"):
        assert start[key] == result[key]
    assert result["fresh_ordered_metadata_pair_sha256"] == prebody["fresh_ordered_metadata_pair_sha256"]
    assert result["body_start_sha256"] == digest(start_path)
    for key, file in (("parser_source_sha256", "literal_membership.py"), ("retrieval_runner_sha256", "acquire_and_compare.py"),
                      ("generated_fixtures_sha256", "fixtures.py")):
        assert start[key] == digest(HERE / file)
    assert 0 <= result["unique_revisions_with_verified_public_main_bytes"] <= result["body_attempts"] <= start["unique_revisions_planned"] <= acquisition["ordered_unique_revision_limit"]
    assert 0 <= result["verified_utf8_bytes"] <= start["publisher_declared_bytes_planned"] <= acquisition["decoded_utf8_wikitext_total_cap_bytes"]
    assert set(result["body_response_bytes"]) == {"decoded_body_bytes", "wire_body_bytes"}
    assert all(0 <= n <= acquisition["wire_and_decoded_json_total_each_cap_bytes"] for n in result["body_response_bytes"].values())
    stop = result["stop_code"]
    assert stop is None or re.fullmatch(r"(?:[a-z][a-z_]+|http_[1-5][0-9]{2})", stop)
    complete = (stop is None and result["unique_revisions_with_verified_public_main_bytes"] == start["unique_revisions_planned"])
    assert result["complete_exact_source_acquisition"] == complete
    if complete:
        assert result["verified_utf8_bytes"] == start["publisher_declared_bytes_planned"]
    cohorts = result["source_parse_counts"]
    assert set(cohorts) == {"early", "late"}
    for c in cohorts.values():
        assert set(c) == set(COUNTERS)
        assert all(type(n) is int and n >= 0 for n in c.values())
        assert c["pairs_considered"] == 6 * complete
        assert sum(c[k] for k in ("unresolved_document_pairs", "no_shared_named_section_pairs",
                                  "pairs_with_shared_named_section", "parser_disagreement_pairs")) == c["pairs_considered"]
        assert c["shared_named_sections"] == c["unresolved_shared_sections"] + c["qualified_named_sections"] + c["empty_both_shared_sections"]
        assert c["qualified_named_sections"] == c["unchanged_named_sections"] + c["changed_named_sections"]
        assert c["changed_named_sections"] == c["exact_one_to_two_sections"] + c["exact_two_to_one_sections"] + c["other_roster_change_sections"]
        assert c["exact_one_to_two_sections"] <= c["additions_anchoring_prior_absence"]
        assert c["exact_two_to_one_sections"] <= c["removals_anchoring_later_absence"]
        assert c["pairs_with_exact_one_two_change"] <= c["pairs_with_changed_section"] <= c["pairs_with_qualified_section"] <= c["pairs_with_shared_named_section"]
    for name, counter in (("candidate_any_membership_change_gate", "pairs_with_changed_section"),
                          ("candidate_exact_one_two_gate", "pairs_with_exact_one_two_change")):
        assert result[name] == (complete and all(c[counter] >= 2 and c["parser_disagreement_pairs"] == 0 for c in cohorts.values()))
    print("Verified prebody provenance, exact source fingerprints, bounded acquisition and count-only decisions.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path)
    p.add_argument("prior_result", type=Path)
    p.add_argument("prior_lock", type=Path)
    args = p.parse_args()
    verify(args.result, args.prior_result, args.prior_lock)
