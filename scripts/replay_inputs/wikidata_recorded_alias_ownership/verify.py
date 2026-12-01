"""Verify archived source commitments and counts without fetching entity bodies."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_pin(row):
    assert {"qid", "rev", "timestamp", "cutoff", "publisher_sha1", "size"} <= row.keys()
    assert row["timestamp"] <= row["cutoff"] and row["size"] > 0
    for k in ("action_api_response_sha256","entity_data_response_sha256","en_projection_sha256"):
        assert len(row[k]) == 64


def main():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        assert checksum == digest(HERE / name)
    work = HERE / "audited-v1"
    records = load(work / "history-receipt.json")
    a = load(work / "projection-aggregate.json")
    p = load(work / "selected-bodies.json")
    assert len(records) == 32 and sum(bool(r.get("eligible_body")) for r in records) == 29
    assert p["metadata_sha256"] == digest(work / "history-receipt.json")
    assert p["body_protocol_sha256"] == digest(HERE / "body-protocol.json")
    assert a["body_protocol_sha256"] == p["body_protocol_sha256"]
    assert a["projection_protocol_sha256"] == digest(HERE / "projection-protocol.json")
    assert a["metadata_protocol_sha256"] == digest(HERE / "metadata-protocol.json")
    assert not a["stored_bytes_identified"] and not a["first_public_clock_verified"]
    assert a["matched_groups"] == 0 and not a["body_advance"]
    assert sum(g["cohort"] == "primary" for g in a["groups"].values()) == 3
    pins = [p for g in a["groups"].values() for p in g["revisions_verified"]]
    assert a["snapshots_verified"] == len(pins) == 28
    for p in pins:
        check_pin(p)
    b = load(work / "recorded-absence-sensitivity.json")
    c = load(work / "owner-growth-counts.json")
    assert b["original_projection_aggregate_sha256"] == digest(work / "projection-aggregate.json")
    assert b["recorded_creation_sha256"] == digest(work / "creation-receipt.json")
    assert c["recorded_sensitivity_sha256"] == digest(work / "recorded-absence-sensitivity.json")
    assert b["kept_original_progress_gate"] == a["body_advance"]
    x = b["groups"]["x"]
    assert x["previous_incomplete_group_outcome"]["strict_1_to_2"] == 1
    assert x["outcomes"]["labels_and_aliases"]["strict_1_to_2"] == 0
    assert c["monotone_owner_cardinality"]["x"]["additions_with_disjoint_stable_control"] == {"0->1":4,"1->3":1}
    assert c["monotone_owner_cardinality"]["meta"]["additions_with_disjoint_stable_control"] == {"0->1":5}
    film = HERE / "film_title_transfer"
    out = film / "fixed-v1"
    f = load(out / "aggregate.json")
    assert f["protocol_sha256"] == digest(film / "protocol.json")
    schema = load(out / "projection-schema-receipt.json")
    locations = (HERE, film, out)
    for name, recorded in schema["hashes"].items():
        files = [d / name for d in locations if (d / name).is_file()]
        assert any(digest(p) == recorded for p in files)
    assert schema["covering_two_api_projections"] == {"aliases":1}
    assert len(load(out / "history-receipt.json")) == 30
    assert f["qualifying_groups"] == 4 and f["advance_to_typed_pilot"]
    assert not f["first_ever_public_clock_verified"] and not f["reader_scores_run"]
    assert not f["group_rows"]["it"]["complete"]
    assert f["group_rows"]["it"]["body_requests_skipped_for_unresolved_group"]
    pins = []
    for name, row in f["group_rows"].items():
        if name != "it":
            assert row["complete"]
            assert row["labels_and_aliases"]["change_candidates_with_disjoint_stable_control"]["strict_1_to_2"] == 1
            assert row["canonical_labels"]["change_candidates_with_disjoint_stable_control"]["strict_1_to_2"] == 1
            pins.extend(row["verified_body_pins"])
    assert len(pins) == 20
    for p in pins:
        check_pin(p)
    assert not (set(load(out / "resolve-receipt.json")["mapping"].values()) & set(load(work / "resolve-receipt.json")["mapping"].values()))
    print("Verified both frozen source rosters, 28 + 20 dual-snapshot pins, recorded-absence sensitivity and 4 qualifying film groups.")


if __name__ == "__main__":
    main()
