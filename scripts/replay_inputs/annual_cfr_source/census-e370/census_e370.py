"""Run the exact owner-local E362 four-volume commissioning census."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path

from contract_e370 import (CENSUS, CENSUS_AUTH, FRAME, IDENTITY_V1, METADATA, PROTOCOL, STUDY,
                           TRANSPORT, XSD, Stop, actual_volume, chapter_matches, need, private_read,
                           read_json, receipts, seal)
from identity_e370 import arguments, identified_projection, identity
from match_e370 import UNIT_CLASSES, summarize_block
import events_e370
import tree_e370


IDENTITY_V2 = "f4475a5232e5ce4fe4558588a9dfdb1e5a47d0a9ff6778838f6b401c589dd093"
CLASSES = (13, 16)


def qualified_identity(path):
    stamp = read_json(private_read(path, 1 << 20, IDENTITY_V2, permissions=False))
    need(stamp["study"] == STUDY and stamp["census"] == CENSUS and stamp["phase"] == "commissioning" and
         stamp["status"] == "four-volume-identity-qualified" and stamp["identity_qualified_volumes"] == 4 and
         stamp["commissioning_body_custody_sha256"] == TRANSPORT and stamp["commissioning_metadata_sha256"] == METADATA and
         stamp["protocol_sha256"] == PROTOCOL and stamp["frame_sha256"] == FRAME and
         stamp["publisher_xsd_sha256"] == XSD and stamp["previous_identity_stop_sha256"] == IDENTITY_V1 and
         stamp["content_comparisons_executed"] is False and stamp["replication_xml_opened"] is False and
         stamp["raw_or_candidate_content_exported"] is False and len(stamp["editions"]) == 4,
         "affirmative-four-edition-identity-v2-required")
    return {row["edition_id"]: row for row in stamp["editions"]}


def volume(raw, spec):
    fields, passive = identified_projection(raw)
    matches, status = chapter_matches(fields, spec)
    need(status["declared_body_chapter_verified"], "qualified-licensed-chapter-anchor-absent")
    point, = matches
    left, left_counts = tree_e370.extract(raw, point, spec)
    right, right_counts = events_e370.extract(raw, point, passive, spec)
    need(Counter(left) == Counter(right) and left_counts == right_counts,
         "independent-complete-section-and-paragraph-projections-disagree")
    return left, left_counts


def gate(by_title):
    need(set(by_title) == {"13", "16"}, "incomplete-commissioning-title-decision")
    counts = {title: block["deterministic_matched_pairs"] for title, block in by_title.items()}
    by_units = {unit: sum(block["matched_classes"][unit] for block in by_title.values()) for unit in UNIT_CLASSES}
    classes = sum(v > 0 for v in by_units.values())
    matched = sum(counts.values())
    return {"matched_pairs_by_title": counts, "matched_pairs_by_semantic_class": by_units,
            "semantic_unit_class_count": classes, "commissioning_matched_pairs": matched,
            "commissioning_gate_passed": matched >= 6 and min(counts.values()) >= 2 and classes >= 2}


def run(args):
    need(args.authorization == CENSUS_AUTH, "authorized-four-only-source-census-required")
    inventory = receipts(args)
    accepted = qualified_identity(args.identity_v2)
    stage = {
        "study": STUDY, "census": CENSUS, "phase": "commissioning", "protocol_sha256": PROTOCOL,
        "frame_sha256": FRAME, "commissioning_metadata_sha256": METADATA,
        "commissioning_body_custody_sha256": TRANSPORT, "publisher_xsd_sha256": XSD,
        "affirmative_identity_v2_sha256": IDENTITY_V2, "preserved_identity_v1_stop_sha256": IDENTITY_V1,
        "replication_xml_opened": False, "raw_or_candidate_content_exported": False,
        "publication_reconstruction_or_regulatory_applicability_claimed": False,
    }
    panels = defaultdict(list)
    disposition = []
    for spec, pin in inventory:
        safe = {key: spec[key] for key in ("edition_id", "title", "volume", "revision")}
        safe.update(input_sha256=pin["sha256"], xml_bytes=pin["bytes"])
        try:
            raw = actual_volume(args.objects, spec, pin)
            replay = identity(raw, spec)
            original = accepted[spec["edition_id"]]
            need(replay["identity_qualified"] is True and original == {**safe, **replay},
                 "affirmative-identity-v2-volume-replay-changed")
            sections, counts = volume(raw, spec)
            need(counts["body_parts_seen"] == replay["target_scope_part_containers_observed"] and
                 counts["body_parts_seen"] - counts.get("body_parts_without_one_printed_identifier", 0) ==
                 replay["target_scope_parts_with_printed_part_number"], "identity-and-content-part-roster-disagrees")
        except Stop as failure:
            safe.update(content_parsed_equal=False, stop_code=str(failure))
        else:
            safe.update(content_parsed_equal=True, verified_body_section_records=len(sections),
                        **counts)
            panels[spec["title"]].append((spec, sections))
        disposition.append(safe)
    stage["edition_projection"] = disposition
    stage["complete_volume_objects_verified"] = sum(record["content_parsed_equal"] for record in disposition)
    if stage["complete_volume_objects_verified"] != 4:
        return {**stage, "status": "independent-projection-stop", "content_comparisons_executed": False}
    by_title = {}
    for title in CLASSES:
        two = sorted(panels[title], key=lambda entry: entry[0]["revision"])
        need(len(two) == 2 and two[0][0]["revision"] < two[1][0]["revision"], "edition-pair-order-changed")
        by_title[str(title)] = summarize_block(two[0][1], two[1][1], [one[0] for one in two])
    decision = gate(by_title)
    return {**stage, **decision, "content_comparisons_executed": True,
            "status": "source-qualified" if decision["commissioning_gate_passed"] else "capacity-below-source-floor",
            "by_title": by_title,
            "department_agency_title_clusters": 2, "replication_clusters_evaluated": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--identity-v2", type=Path, required=True)
    inputs = parser.parse_args()
    os.umask(0o077)
    try:
        print(seal(inputs.output, run(inputs)))
    except (Stop, OSError, ValueError, TypeError, KeyError, ImportError):
        raise SystemExit("E370 census stopped before a safe content release at an owner custody or policy gate.") from None
