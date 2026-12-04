"""Invented-schema smoke checks for the source-only census."""

from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import census_maven as census


def spans(body, surface, prefix, field):
    return [{field: surface, "id": f"{prefix}-{occurrence}", "offset": [match.start(), match.end()]}
            for occurrence, match in enumerate(re.finditer(rf"\b{re.escape(surface)}\b", body))]


def example(identity, title, *, body=None, second_kind="Person", triggers=("awarded", "awarded"),
            labels=("Rowan", "River"), role="Recipient"):
    if body is None:
        body = f"The judges {triggers[0]} {labels[0]} a vase. The panel {triggers[1]} {labels[1]} a mug."
    events = []
    for i in range(2):
        marked = spans(body, triggers[i], f"trigger-{i}", "trigger_word")
        event_mention = marked[i if triggers[0] == triggers[1] else 0]
        events.append({"id": f"event-{i}", "type": "Award", "type_id": 17,
                       "mention": [event_mention], "argument": {role: [{"entity_id": f"entity-{i}"}]}})
    entities = [{"id": f"entity-{i}", "type": kind, "mention": spans(body, label, f"entity-{i}", "mention")}
                for i, (label, kind) in enumerate(zip(labels, ("Person", second_kind), strict=True))]
    return {"id": identity, "title": title, "document": body, "events": events, "entities": entities,
            "negative_triggers": []}


def jsonl(rows):
    return b"".join((json.dumps(row) + "\n").encode() for row in rows)


def deny(fn, message):
    try:
        fn()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"expected rejection: {message}")


def check_sampling():
    rows = [{"id": str(i), "title": f"Invented title {i}"} for i in range(520)]
    first_total, first = census.sample_catalog(BytesIO(jsonl(rows)))
    second_total, second = census.sample_catalog(BytesIO(jsonl(reversed(rows))))
    assert first_total == second_total == 520
    assert len(first) == len(second) == 512
    assert [row[:2] for row in first] == [row[:2] for row in second]
    deny(lambda: census.sample_catalog(BytesIO(jsonl([*rows, rows[0]]))), "duplicate publisher document")
    deny(lambda: census.sample_catalog(BytesIO(b"null\n")), "publisher document")


def check_geometry():
    simple = example("dry-0", "Invented awards")
    hard = example("dry-1", "Invented recipients", body=(
        "Rowan spoke at the event. River said the board awarded a vase, citing its report. "
        "River spoke at the ceremony. Rowan said the panel awarded a mug, citing its notes."
    ))
    wrong_type = example("dry-2", "Invented wrong type", second_kind="Place")
    wrong_copy = example("dry-3", "Different trigger", triggers=("awarded", "granted"))
    lexical = example("dry-4", "Overlap", labels=("Winner", "River"), role="Winner")
    wrong_role = example("dry-5", "Wrong role")
    wrong_role["events"][1]["argument"] = {"Donor": [{"entity_id": "entity-1"}]}
    generic_type = example("dry-6", "Ambiguous type", second_kind="Other")
    generic_type["entities"][0]["type"] = "Other"
    decode = lambda row: census.decode_document(row, row["id"], row["title"])
    _, _, simple_families = census.families_for(decode(simple))
    assert len(simple_families) == 1 and not simple_families[0].hard
    _, _, hard_families = census.families_for(decode(hard))
    assert len(hard_families) == 1 and hard_families[0].hard
    assert hard_families[0].baselines["nearest_mention"]["correct_views"] == 0
    _, confusion, families = census.families_for(decode(wrong_type))
    assert not families and confusion["entity_type_or_uninformative_type"] == 1
    _, confusion, families = census.families_for(decode(generic_type))
    assert not families and confusion["entity_type_or_uninformative_type"] == 1
    counts, _, families = census.families_for(decode(wrong_copy))
    assert not families and counts["exact_trigger_copy_pairs"] == 0
    counts, _, families = census.families_for(decode(lexical))
    assert not families and counts["query_answer_surface_overlap_pairs"] == 1
    counts, _, families = census.families_for(decode(wrong_role))
    assert not families and not counts
    changed = deepcopy(simple)
    changed["events"][1]["mention"][0]["offset"][1] -= 1
    deny(lambda: decode(changed), "round trip")
    changed = deepcopy(simple)
    changed["events"][1]["argument"]["Recipient"][0]["entity_id"] = "invented-missing"
    deny(lambda: decode(changed), "unknown entity")
    return simple, hard, wrong_type


def check_aggregate(simple, hard, wrong_type):
    repeated = " ".join(f"inventory{i}" for i in range(26))
    simple["title"] = "Study report (region north)"
    hard["title"] = "Study report (region south)"
    simple["document"] += " North opening " + repeated + " north closing."
    hard["document"] += " South opening " + repeated + " south closing."
    history = {"title": {census.text_digest(census.normalize(simple["title"]))}, "body": set(), "passage": set()}
    raw = jsonl([simple, hard, wrong_type])
    with TemporaryDirectory() as work:
        path = Path(work) / "train.jsonl"
        path.write_bytes(raw)
        path.chmod(0o600)
        archive_path = Path(work) / "fixture.zip"
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as fixture_zip:
            fixture_zip.writestr("release/train.jsonl", raw)
            fixture_zip.writestr("release/valid.jsonl", b"unread malformed fixture content")
        archive_path.chmod(0o600)
        archive_data = archive_path.read_bytes()
        lock = {"study": census.STUDY, "publisher_revision": census.REVISION, "publisher_version": "1.0",
                "publisher_object": census.PUBLISHER_OBJECT, "archive_filename": census.ARCHIVE_NAME,
                "archive_sha256": census.ARCHIVE_PIN, "archive_bytes": census.ARCHIVE_BYTES,
                "history_sha256": "a" * 64, "train_member": "release/train.jsonl",
                "train_sha256": census.digest(raw), "train_bytes": len(raw),
                "intended_use_basis": "acl-2024-ethical-considerations:event-argument-research"}
        fixture_lock = lock | {"archive_sha256": census.digest(archive_data), "archive_bytes": len(archive_data)}
        true_open = ZipFile.open
        opened = []

        def watch_open(zipped, member, *args, **kwargs):
            opened.append(member.filename)
            return true_open(zipped, member, *args, **kwargs)

        with patch.object(ZipFile, "open", watch_open):
            census.verify_archive_training_member(archive_path, fixture_lock)
        assert opened == ["release/train.jsonl"]
        deny(lambda: census.verify_archive_training_member(archive_path, fixture_lock | {"train_sha256": "c" * 64}),
             "digest differs inside")
        deny(lambda: census.checked_authority(fixture_lock), "differs from the verified Drive object")
        receipt = census.run(path, census.checked_authority(lock), history, limit=3, allow_small_fixture=True)
        assert receipt["funnel_pair_counts"]["qualified_pairs"] == 2 and receipt["funnel_pair_counts"]["hard_geometry_pairs"] == 1
        assert receipt["components"]["primary"]["qualified_components"] == 1
        assert receipt["components"]["adverse"]["qualified_components"] == 0
        assert receipt["distinct_recorded_edge_pairs_by_reason"]["parenthetical_topic"] == 1
        assert receipt["distinct_recorded_edge_pairs_by_reason"]["repeated_24_token_passage"] == 1
        assert receipt["query_without_anchor_position"]["strict_family_success_ceiling"] == 0
        assert not receipt["development_geometry_gate_passes"]
        window = census.text_digest(" ".join(repeated.split()[:24]))
        candidate_overlap = census.run(
            path, lock, {"title": set(), "body": set(), "passage": {window}}, limit=3, allow_small_fixture=True,
        )
        assert candidate_overlap["direct_historical_matches_by_fingerprint_kind"] == {"registered_24_word_passage": 2}
        assert candidate_overlap["components"]["primary"]["qualified_components"] == 0
        output = json.dumps(receipt)
        assert all(value not in output for value in ("dry-0", "dry-1", "invented-fixture.zip", "Rowan", "inventory17"))
        deny(lambda: census.run(path, lock, history), "cannot supply 512")
        deny(lambda: census.checked_authority(lock | {"train_member": "release/../train.jsonl"}), "publisher training member")
        path.write_bytes(raw + b"\n")
        deny(lambda: census.run(path, lock, history, limit=3, allow_small_fixture=True), "does not match")


if __name__ == "__main__":
    check_sampling()
    check_aggregate(*check_geometry())
    print("Invented schema, 512-article roster, competing positive labels, hard controls, and history audit passed.")
