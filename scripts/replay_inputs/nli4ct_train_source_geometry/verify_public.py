#!/usr/bin/env python3
"""Verify public provenance and diagnose exact range boundaries on generated ZIP inputs."""

from io import BytesIO
import json
from pathlib import Path
import zipfile

from isolate_train import digest, extract_train, index_archive


BASE = Path(__file__).resolve().parent
REPO = BASE.parents[2]
RESULTS = REPO / "results/general_benchmarks_evidence_loss"


class FixtureRanges:
    def __init__(self, data):
        self.raw = data
        self.total = len(data)
        self.requests = []

    def get(self, label, size, start):
        self.requests.append((label, start, start + size))
        return self.raw[start:start + size]


def fixture(caps):
    for method in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        output = BytesIO()
        with zipfile.ZipFile(output, "w", method) as z:
            z.writestr("fixture/dev.json", b"private development fixture")
            z.writestr("fixture/train.json", b"expected public train fixture")
            z.writestr("fixture/test.json", b"private test fixture")
        remote = FixtureRanges(output.getvalue())
        receipt = {}
        train, boundary = index_archive(remote, caps, receipt, remote.total)
        assert extract_train(remote, train, boundary) == b"expected public train fixture"
        assert len(remote.requests) == 5
        assert all(train[7] <= first < last <= boundary for _, first, last in remote.requests[2:])


def read(path):
    return json.loads(path.read_bytes())


def main():
    manifest = read(BASE / "publication-manifest.json")
    for name, sha in manifest["replay_files"].items():
        assert digest((BASE / name).read_bytes()) == sha, name
    for name, sha in manifest["aggregate_files"].items():
        assert digest((RESULTS / name).read_bytes()) == sha, name
    protocol = read(BASE / "protocol.json")
    fixture(protocol["caps"])
    index = read(BASE / "explicit-index-receipt.json")
    member = read(BASE / "training-acquisition-receipt.json")
    assert member["events"][:2] == index["events"]
    assert member["archive_index"] == index["archive_index"]
    assert member["archive_index"]["train_member_count"] == 1
    assert member["test_development_annotation_payloads_requested"] == member["trial_report_payloads_requested"] == 0
    assert [item["accepted_bytes"] for item in member["events"]] == [22, 116944, 30, 24, 147285]
    assert all(item["http_status"] == 206 and item["accepted_bytes"] == item["requested_bytes"] for item in member["events"])
    metadata = read(BASE / "publisher-metadata-receipt.json")
    assert int(metadata["publisher_blob_headers"]["content_length"]) == metadata["publisher_git_contents_metadata"]["archive_bytes"] == member["expected_archive_bytes"]
    assert read(BASE / "primary-index-receipt.json")["events"][0]["accepted_bytes"] == 0
    geometry = read(RESULTS / "ld-nli4ct-train-geometry.json")
    switch = read(RESULTS / "ld-nli4ct-train-context-switch.json")
    assert geometry["train_member_sha256"] == switch["train_member_sha256"] == member["train_member"]["sha256"]
    result = geometry["result"]
    assert result["all_single"]["rows"] + result["all_comparison"]["rows"] == result["rows"] == 1700
    assert result["graphs"]["shared_report"]["rows_by_label"] == {"Contradiction": 850, "Entailment": 850}
    pair = result["short_same_report_section_opposition"]
    assert pair["identical_indices"]["annotation_pairs"] == pair["same_width"]["annotation_pairs"] == 128
    assert pair["disjoint"]["annotation_pairs"] == result["semantic_donors_verified"] == 0
    assert result["short_with_opposition_and_two_equal_line_index_gap_windows"]["components_with_both_labels"] == 4
    assert switch["result"]["identical_statement_text"]["annotation_pairs"] == 8
    assert switch["result"]["exact_statement_distinct_gold_context"]["annotation_pairs"] == 0
    print("NLI4CT training-member provenance and annotation-only geometry verified.")


if __name__ == "__main__":
    main()
