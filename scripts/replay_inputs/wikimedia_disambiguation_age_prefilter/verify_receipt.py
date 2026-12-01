"""Validate the published count-only artifact without performing network I/O."""

import argparse
import json
from pathlib import Path
import re

from age_prefilter import HERE, PRIOR, PROTOCOL_SHA256, STATUS, digest, read_protocol


HEX = re.compile(r"[0-9a-f]{64}")


def load(path):
    return json.loads(path.read_bytes())


def hex_digest(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def check(args):
    plan = read_protocol()
    result, started = load(args.result), load(args.started)
    assert set(result) == {
        "age_prefilter_gate", "age_screen_counts", "attempts_total", "body_bytes", "category_counts",
        "category_response_sha256", "content_requests", "editor_field_requests", "endpoint_cohorts",
        "generated_fixture_gate", "grouping_counts", "prefilter_lock_sha256", "prior_category_response_sha256",
        "prior_metadata_runner_sha256", "prior_slice_members_checked", "protocol", "protocol_sha256",
        "raw_response_rows_written", "runner_sha256", "scope", "source_metadata_advance_gate",
        "stage_attempts", "started_receipt_sha256", "stop_code",
    }
    assert result["protocol"] == plan["protocol"]
    assert result["scope"] == "Dated availability of current category members and visible revision hash differences."
    assert result["protocol_sha256"] == started["protocol_sha256"] == PROTOCOL_SHA256
    assert result["runner_sha256"] == started["runner_sha256"] == digest(HERE / "age_prefilter.py")
    assert result["started_receipt_sha256"] == digest(args.started)
    assert started["generated_fixture_sha256"] == digest(HERE / "check_fixture.py")
    assert set(started) == {"generated_fixture_sha256", "protocol_sha256", "runner_sha256", "started_at_utc"}
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", started["started_at_utc"])
    assert plan["prospective_protocol_sha256"] == digest(HERE.parent / PRIOR / "prospective-source.md")
    assert result["prior_metadata_runner_sha256"] == plan["prior_metadata_runner_sha256"] == digest(
        HERE.parent / PRIOR / "revision_metadata.py"
    )
    assert result["prior_category_response_sha256"] == plan["prior_category_response_sha256"]
    assert result["prior_slice_members_checked"] == plan["prior_category_members"] == 25
    assert result["generated_fixture_gate"] is True
    assert all(result[k] == 0 for k in ("content_requests", "editor_field_requests", "raw_response_rows_written"))
    attempts, cap = result["stage_attempts"], plan["pacing"]
    assert set(attempts) == set(cap["stage_attempt_caps"]) and attempts["category"] == 1
    assert all(type(n) is int and 0 <= n <= cap["stage_attempt_caps"][stage] for stage, n in attempts.items())
    assert 1 <= sum(attempts.values()) == result["attempts_total"] <= cap["total_attempt_cap"]
    sizes = result["body_bytes"]
    assert set(sizes) == {"wire_body_bytes", "decoded_body_bytes"}
    assert 0 <= sizes["wire_body_bytes"] <= cap["total_wire_bytes"]
    assert 0 <= sizes["decoded_body_bytes"] <= cap["total_decoded_bytes"]
    stop = result["stop_code"]
    assert stop is None or re.fullmatch(r"(?:[a-z][a-z_]+|http_[1-5][0-9]{2})", stop)
    category, groups, age = result["category_counts"], result["grouping_counts"], result["age_screen_counts"]
    assert set(age) == set(STATUS) and all(type(n) is int and n >= 0 for n in age.values())
    assert 0 <= attempts["age"] - sum(age.values()) <= int(stop is not None)
    if category is None:
        assert groups is None and attempts["age"] == attempts["endpoint"] == 0 and stop is not None
        assert result["category_response_sha256"] is None or hex_digest(result["category_response_sha256"])
    else:
        assert hex_digest(result["category_response_sha256"])
        assert set(category) == {"returned_rows", "continuation_used", "remote_continuation_offered"}
        assert category["continuation_used"] is False and type(category["remote_continuation_offered"]) is bool
        assert set(groups) == {"old_overlap_groups", "old_overlap_rows", "disjoint_unique_groups", "disjoint_duplicate_rows"}
        assert all(type(n) is int and n >= 0 for n in groups.values())
        unique = groups["disjoint_unique_groups"]
        assert 0 <= groups["old_overlap_groups"] <= groups["old_overlap_rows"]
        assert category["returned_rows"] == unique + groups["old_overlap_rows"] + groups["disjoint_duplicate_rows"]
        assert 0 <= attempts["age"] <= unique <= category["returned_rows"] <= 24
    assert result["age_prefilter_gate"] == (age["visible"] == plan["selection"]["eligible_groups"])
    if result["age_prefilter_gate"]:
        lock = load(args.lock)
        assert set(lock) == {
            "category_response_sha256", "endpoint_attempts_before_freeze", "prior_category_response_sha256",
            "prior_slice_members_checked", "protocol", "protocol_sha256", "selected_ordinal_cohort_and_age_metadata_sha256",
            "selection", "stage_attempts_at_freeze",
        }
        assert result["prefilter_lock_sha256"] == digest(args.lock)
        for key in ("protocol", "protocol_sha256", "category_response_sha256", "prior_category_response_sha256",
                    "prior_slice_members_checked"):
            assert lock[key] == result[key]
        assert hex_digest(lock["selected_ordinal_cohort_and_age_metadata_sha256"])
        assert lock["selection"] == {"early": 6, "late": 6, "age_visible_groups": 12}
        assert lock["endpoint_attempts_before_freeze"] == 0
        assert lock["stage_attempts_at_freeze"] == {**attempts, "endpoint": 0}
    else:
        assert args.lock is None and result["prefilter_lock_sha256"] is None and attempts["endpoint"] == 0
        assert stop is not None
    cohorts = result["endpoint_cohorts"]
    assert set(cohorts) == set(plan["cohorts"])
    assert sum(c["endpoint_attempts"] for c in cohorts.values()) == attempts["endpoint"]
    for row in cohorts.values():
        assert set(row) == {
            "pages_planned", "endpoint_attempts", "complete_records", "missing_page", "no_revision_at_cutoff",
            "hidden_or_incomplete_fields", "complete_pairs", "incomplete_pairs", "different_visible_sha1_pairs",
            "different_byte_size_pairs", "different_revision_id_pairs", "same_revision_consistency_pairs",
        }
        assert all(type(n) is int and n >= 0 for n in row.values())
        assert row["pages_planned"] == 6 and 0 <= row["endpoint_attempts"] <= 12
        classified = sum(row[k] for k in ("complete_records", "missing_page", "no_revision_at_cutoff", "hidden_or_incomplete_fields"))
        assert 0 <= row["endpoint_attempts"] - classified <= int(stop is not None)
        assert 2 * (row["complete_pairs"] + row["incomplete_pairs"]) <= classified
        assert row["complete_pairs"] * 2 <= row["complete_records"]
        assert row["complete_pairs"] == row["same_revision_consistency_pairs"] + row["different_revision_id_pairs"]
        assert row["different_byte_size_pairs"] <= row["different_visible_sha1_pairs"] <= row["different_revision_id_pairs"]
        if stop is None:
            assert 2 * (row["complete_pairs"] + row["incomplete_pairs"]) == classified
    gate = plan["gate"]
    assert result["source_metadata_advance_gate"] == (
        stop is None and result["age_prefilter_gate"] and attempts["endpoint"] == gate["required_endpoint_attempts"]
        and all(row["complete_pairs"] >= gate["min_complete_pairs_per_cohort"]
                and row["different_visible_sha1_pairs"] >= gate["min_changed_visible_sha1_pairs_per_cohort"]
                for row in cohorts.values())
    )
    print("Count-only receipt schema, exact sources, request caps, freeze and registered decision verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("started", type=Path)
    parser.add_argument("--lock", type=Path)
    check(parser.parse_args())
