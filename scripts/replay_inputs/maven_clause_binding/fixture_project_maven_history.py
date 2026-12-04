"""Invented Parquet and owner handoff tests for the MAVEN history projector."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq

import census_maven as maven
import project_maven_history as history


def deny(fn, phrase):
    try:
        fn()
    except ValueError as error:
        assert phrase in str(error), str(error)
    else:
        raise AssertionError("expected an authenticated source rejection")


def check_hotpot(path):
    long = " ".join(f"invented{i}" for i in range(43))
    rows = [
        {"id": "fictional-known-id", "context": {"title": ["Used article"], "sentences": [[long]]}},
        {"id": "fictional-title-id", "context": {"title": ["Titles_Only"], "sentences": [["Absent body."]]}},
        {"id": "unseen-fictional", "context": {"title": ["Unseen article"], "sentences": [["Unused prose."]]}},
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    bank = history.Footprints()
    reserved = history.hash_id(rows[0]["id"])
    title_pin = history.hash_title("titles only")
    ids, titles = history.project_hotpot_member(path, {reserved, history.hash_id("missing-fictional")}, {title_pin}, bank)
    assert ids == {reserved} and titles == {title_pin}
    assert bank.projected_documents == 1
    assert bank.banks["title"] == {maven.text_digest("used article"), maven.text_digest("titles only")}
    assert bank.banks["body"] == {maven.text_digest(long)}
    assert maven.text_digest(" ".join(long.split()[12:36])) in bank.banks["passage"]
    assert maven.text_digest(" ".join(long.split()[-24:])) in bank.banks["passage"]
    assert maven.text_digest("absent body") not in bank.banks["body"]
    return bank


def check_twowiki(path):
    rows = [
        {"id": "historical", "type": "bridge", "question": "Old line?", "context": [("Bound source", ["Known text."])]},
        {"id": "via-extra-wording", "type": "compositional", "question": "old line", "context": [("Stable text", ["Other text."])]},
        {"id": "untouched", "type": "compositional", "question": "Open new?", "context": [("Fresh source", ["Fresh prose."])]},
    ]
    old = SimpleNamespace(
        publisher_rows=lambda _: iter(rows), content_id=maven.text_digest,
        paired_field=lambda value, keys: value, whole_row=lambda row: row,
    )
    helper = SimpleNamespace(question_keys=lambda q, _: {maven.text_digest(maven.normalize(q))})
    def register(row):
        exposure.ids.add(row["id"])
        exposure.questions.add(maven.text_digest(maven.normalize(row["question"])))

    exposure = SimpleNamespace(ids={"historical"}, questions=set(), register=register)
    bank = history.Footprints()
    assert history.publisher_2wiki(path, exposure, old, helper, bank, legacy=True) == ({"historical"}, 2, 3)
    assert history.publisher_2wiki(path, exposure, old, helper, bank, legacy=False) == (
        {"historical", "via-extra-wording"}, 1, 3,
    )
    assert maven.text_digest("stable text") in bank.banks["title"]
    assert maven.text_digest("fresh source") not in bank.banks["title"]
    return bank


def arrays(bank):
    return {kind: sorted(values) for kind, values in bank.banks.items()}


def check_merge(root, twowiki, hotpot):
    empty = arrays(history.Footprints())
    prior = {"study": history.STUDY, "phase": "twowiki", "publisher_member_sha256": history.TWOWIKI,
             "membership_pins": {"twowiki_receipt": history.BASE_RECEIPT, "twowiki_older": history.OLD_MANIFEST,
                                 "twowiki_supplement": history.NEW_MANIFEST},
             "banks": {"twowiki": arrays(twowiki), "hotpot_archives": empty, "retained_other": empty},
             "replay_counts": {
                 "legacy_archives_authenticated": 115, "supplement_authorities_authenticated": 19,
                 "twowiki_dev_historical_id_or_question_matches": 1, "twowiki_train_historical_id_or_question_matches": 1,
                 "twowiki_train_after_supplement_id_or_question_matches": 2, "hotpot_live_display_occurrences": 576,
             },
             "projection_counts": {"twowiki": twowiki.summary(), "hotpot_archives": history.Footprints().summary(),
                                   "retained_roles_other": history.Footprints().summary()}}
    hot = {"study": history.STUDY, "phase": "hotpot", "publisher_member_sha256": list(history.HOTPOT),
           "membership_pins": {"hotpot_older": history.HOTPOT_BASE, "hotpot_additions": history.HOTPOT_ADDITIONS},
           "banks": {"hotpot_publisher": arrays(hotpot)},
           "replay_counts": {"reserved_ids": 2, "ids_resolved": 1, "ids_unresolved": 1,
                             "reserved_titles": 1, "titles_resolved": 1, "titles_unresolved": 0,
                             "title_only_matches_did_not_admit_bodies": True},
           "projection_counts": {"hotpot_publisher": hotpot.summary()}}
    part_two, part_hot = root / "two.private.json", root / "hot.private.json"
    args = SimpleNamespace(
        twowiki_part=part_two, hotpot_part=part_hot,
        twowiki_part_sha256=history.dump_once(part_two, prior), hotpot_part_sha256=history.dump_once(part_hot, hot),
        optional=[],
    )
    combined, safe = history.combine(args)
    lookup, coverage = maven.checked_history(combined)
    assert len(lookup["title"]) == 4
    assert coverage == Counter({"unavailable": 3, "partial": 2})
    assert "fingerprints" not in safe and maven.text_digest("stable text") not in json.dumps(safe)
    assert all(name not in json.dumps(safe) for name in ("fictional-known-id", "used article", str(root)))
    assert history.dump_once(root / "combine-one.private.json", combined) == history.dump_once(root / "combine-two.private.json", combined)

    optional_path = root / "optional.private.json"
    optional = {"study": history.STUDY, "dataset": "docred", "authorities_sha256": ["a" * 64],
                "fingerprints": {"title": ["b" * 64], "body": [], "passage": []}}
    optional_pin = history.dump_once(optional_path, optional)
    args.optional = [("docred", str(optional_path), optional_pin)]
    _, safe = history.combine(args)
    assert safe["coverage"]["docred"] == "partial" and safe["coverage"]["ropes"] == "unavailable"
    assert safe["typed_optional_inputs"]["docred"]["fields"]["title"] == 1
    invalid = hot | {"replay_counts": hot["replay_counts"] | {"ids_resolved": "invented-protected-id"}}
    invalid_path = root / "invalid.private.json"
    invalid_pin = history.dump_once(invalid_path, invalid)
    deny(lambda: history.part(invalid_path, invalid_pin, "hotpot", ("hotpot_publisher",)), "nonnumeric")
    with part_hot.open("ab") as handle:
        handle.write(b"\n")
    deny(lambda: history.combine(args), "JSON input differs")


if __name__ == "__main__":
    with TemporaryDirectory() as stage:
        root = Path(stage)
        one = check_twowiki(root)
        two = check_hotpot(root / "invented.parquet")
        check_merge(root, one, two)
    print("Invented publisher joins, typed partial coverage, owner merge, and tamper stop passed.")
