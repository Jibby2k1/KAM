#!/usr/bin/env python3
"""Verify the count-only Wikimedia metadata receipt offline."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULT = REPO / "results/general_benchmarks_evidence_loss/ld-wikimedia-disambiguation-metadata.json"
RESULT_SHA = "e249bab8321b7b0604e110363806ea5a775d93a666cc10ca301c23e39ccac580"


def verify(category=None):
    raw = RESULT.read_bytes()
    assert sha256(raw).hexdigest() == RESULT_SHA
    receipt = json.loads(raw)
    plan_raw = (HERE / "revision-metadata-protocol.json").read_bytes()
    plan = json.loads(plan_raw)
    assert receipt["protocol_sha256"] == sha256(plan_raw).hexdigest()
    assert receipt["runner_sha256"] == sha256((HERE / "revision_metadata.py").read_bytes()).hexdigest()
    assert receipt["protocol"] == plan["protocol"] and receipt["input_sha256"] == plan["input_sha256"]
    assert receipt["content_requests"] == receipt["raw_response_rows_written"] == 0
    cohorts = receipt["responses_by_cohort"]
    assert set(cohorts) == set(plan["cohorts"]) == {"early", "late"}
    assert sum(row["attempts"] for row in cohorts.values()) == receipt["attempts_total"] == 24
    for row in cohorts.values():
        assert row["pages_planned"] == row["complete_pairs"] + row["incomplete_pairs"] == 6
        assert row["decoded_responses"] == row["attempts"] == 12
        assert row["different_visible_sha1_pairs"] <= row["different_revision_id_pairs"] <= row["complete_pairs"]
        assert row["different_revision_id_pairs"] + row["same_revision_consistency_pairs"] == row["complete_pairs"]
    assert [cohorts[tag]["complete_pairs"] for tag in ("early","late")] == [6,4]
    assert [cohorts[tag]["different_visible_sha1_pairs"] for tag in ("early","late")] == [5,2]
    assert cohorts["late"]["complete_records"] + cohorts["late"]["no_revision_at_cutoff"] == 12
    assert receipt["stop_code"] is None
    complete_gate = all(row["complete_pairs"]>=5 and row["different_visible_sha1_pairs"]>=2 for row in cohorts.values())
    assert receipt["source_metadata_advance_gate"] is complete_gate is False
    caps = plan["pacing"]
    volume = receipt["data_transfer"]
    assert 0 < volume["wire_body_bytes"] <= caps["combined_wire_cap_bytes"]
    assert 0 < volume["decoded_body_bytes"] <= caps["combined_decoded_cap_bytes"]
    if category is not None:
        original = category.read_bytes()
        assert sha256(original).hexdigest() == plan["input_sha256"]
        rows = json.loads(original)["query"]["categorymembers"]
        assert len(rows) == 25 and all(row["ns"]==0 for row in rows)
        assert len({row["pageid"] for row in rows[:12]}) == 12


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category",type=Path,help="optional exact local category metadata snapshot")
    args = parser.parse_args()
    if not __debug__:
        parser.error("verification requires active assertions")
    verify(args.category)
    print("Verified the count-only Wikimedia receipt and its preregistered shortfall without network access.")
