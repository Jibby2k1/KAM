#!/usr/bin/env python3
"""Acquire only freshly sealed single-slot revisions and audit literal source membership."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import sys

from literal_membership import paired_counts
from metadata_replay import PRIOR, STUDY


HERE = Path(__file__).resolve().parent
PROTOCOL_SHA256 = "d35d518db4c632f304387eb7c87d98c3a5ffed3d862d778eeccf1cdfefdebca0"
RECORD_FIELDS = {"revid", "parentid", "timestamp", "size", "sha1"}
COUNTERS = (
    "pairs_considered", "parser_disagreement_pairs", "unresolved_document_pairs", "no_shared_named_section_pairs",
    "pairs_with_shared_named_section", "shared_named_sections", "unmatched_named_sections", "unresolved_shared_sections",
    "empty_both_shared_sections", "qualified_named_sections", "retained_literal_memberships", "unchanged_named_sections",
    "changed_named_sections", "additions_anchoring_prior_absence", "removals_anchoring_later_absence",
    "exact_one_to_two_sections", "exact_two_to_one_sections", "other_roster_change_sections",
    "pairs_with_qualified_section", "pairs_with_changed_section", "pairs_with_exact_one_two_change",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def protocol():
    file = HERE / "body-protocol.json"
    if digest(file) != PROTOCOL_SHA256:
        raise SystemExit("Body protocol fingerprint mismatch.")
    return json.loads(file.read_bytes())


def public_main_text(payload, record, age, stop):
    revisions = age.page_revision_rows(payload, record["pageid"], stop)
    if revisions is None or len(revisions) != 1:
        raise stop("missing_single_pinned_revision")
    revision = revisions[0]
    if set(revision) != RECORD_FIELDS | {"roles", "slots"}:
        raise stop("unexpected_or_hidden_content_revision_fields")
    if any(revision[key] != record[key] or type(revision[key]) is not type(record[key]) for key in RECORD_FIELDS):
        raise stop("pinned_revision_metadata_changed")
    slots = revision["slots"]
    if revision["roles"] != ["main"] or not isinstance(slots, dict) or set(slots) != {"main"}:
        raise stop("pinned_revision_not_single_main_slot")
    slot = slots["main"]
    if not isinstance(slot, dict) or set(slot) != {"content", "size", "sha1", "contentmodel", "contentformat"}:
        raise stop("unexpected_or_hidden_main_slot_fields")
    if slot["contentmodel"] != "wikitext" or slot["contentformat"] != "text/x-wiki":
        raise stop("unexpected_slot_content_model_or_format")
    if slot["sha1"] != record["sha1"] or type(slot["size"]) is not int or slot["size"] != record["size"]:
        raise stop("publisher_main_slot_size_or_sha_changed")
    text = slot["content"]
    if not isinstance(text, str):
        raise stop("unexpected_wikitext_shape")
    try:
        utf8 = text.encode("utf-8")
    except UnicodeError:
        raise stop("wikitext_utf8_encode_failed") from None
    if len(utf8) != record["size"] or sha1(utf8).hexdigest() != record["sha1"]:
        raise stop("fetched_bytes_fail_publisher_size_or_sha")
    return text, len(utf8)


def sealed_records(directory, age, contract):
    public_path = directory / "prebody-seal.json"
    if digest(public_path) != contract["prebody_replay_sha256"]:
        raise SystemExit("Fresh public prebody seal fingerprint mismatch.")
    public = json.loads(public_path.read_bytes())
    private_path = directory / "endpoint-identities.private.json"
    if not public["registered_metadata_replay_gate"] or digest(private_path) != public["private_endpoint_file_sha256"]:
        raise SystemExit("Fresh private prebody manifest fingerprint mismatch or negative upstream gate.")
    rows = json.loads(private_path.read_bytes())
    if len(rows) != 12 or age.canonical_digest(rows) != public["fresh_ordered_metadata_pair_sha256"]:
        raise SystemExit("Fresh ordered 12-pair identity commitment mismatch.")
    return rows, public


def deduplicate(rows, plan):
    unique = {}
    page_ids = set()
    for i, pair in enumerate(rows):
        group = "early" if i % 2 == 0 else "late"
        if len(pair) != 2 or [r["cutoff"] for r in pair] != plan["cohorts"][group]:
            raise SystemExit("Pinned records are not a chronological registered cohort pair.")
        if pair[0]["pageid"] != pair[1]["pageid"] or pair[0]["pageid"] in page_ids:
            raise SystemExit("Pinned pairs do not have separate stable page IDs.")
        page_ids.add(pair[0]["pageid"])
        for record in pair:
            if set(record) != RECORD_FIELDS | {"pageid", "cutoff"}:
                raise SystemExit("Unexpected exact record fields in private manifest.")
            exact = {k: v for k, v in record.items() if k != "cutoff"}
            if unique.setdefault(record["revid"], exact) != exact:
                raise SystemExit("Repeated revision ID differs in immutable metadata.")
    return unique


def run(args):
    contract = protocol()
    sys.path.insert(0, str(args.prior_age_dir.resolve()))
    import age_prefilter as age
    from fixtures import check

    if digest(Path(age.__file__)) != PRIOR["runner_sha256"]:
        raise SystemExit("Frozen transport runner fingerprint mismatch.")
    plan = age.read_protocol()
    prior = age.import_prior(args.prior_age_dir.parent / age.PRIOR / "revision_metadata.py",
                            plan["prior_metadata_runner_sha256"])
    check(age, prior["Stop"])
    if args.metadata_dir is None and args.output is None:
        print("Generated scope, byte integrity and independent syntax-reader checks passed.")
        return
    if args.metadata_dir is None or args.output is None:
        raise SystemExit("The registered live pass requires both --metadata-dir and --output.")
    rules = contract["acquisition"]
    pairs, upstream = sealed_records(args.metadata_dir, age, contract)
    unique = deduplicate(pairs, plan)
    planned_size = sum(x["size"] for x in unique.values())
    if len(unique) > rules["ordered_unique_revision_limit"] or planned_size > rules["decoded_utf8_wikitext_total_cap_bytes"]:
        raise SystemExit("Publisher-size or ordinal preflight exceeds the registered budget.")

    args.output.mkdir(mode=0o700)
    os.umask(0o077)
    start = args.output / "body-start.json"
    age.write_once(start, {
        "study": STUDY,
        "started_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "content_requests_before_start": 0,
        "protocol_sha256": PROTOCOL_SHA256,
        "retrieval_runner_sha256": digest(Path(__file__)),
        "parser_source_sha256": digest(HERE / "literal_membership.py"),
        "generated_fixtures_sha256": digest(HERE / "fixtures.py"),
        "prebody_replay_sha256": contract["prebody_replay_sha256"],
        "fresh_ordered_metadata_pair_sha256": upstream["fresh_ordered_metadata_pair_sha256"],
        "publisher_declared_bytes_planned": planned_size,
        "unique_revisions_planned": len(unique),
    })
    session_plan = {
        **plan,
        "pacing": {
            **plan["pacing"],
            "stage_attempt_caps": {"body": rules["ordered_unique_revision_limit"]},
            "total_attempt_cap": rules["ordered_unique_revision_limit"],
            "min_seconds_after_previous_end": rules["serial_min_seconds_after_previous_end"],
            "per_body_bytes": rules["per_response_wire_and_decoded_json_each_cap_bytes"],
            "total_wire_bytes": rules["wire_and_decoded_json_total_each_cap_bytes"],
            "total_decoded_bytes": rules["wire_and_decoded_json_total_each_cap_bytes"],
        },
    }
    if plan["base_query"]["maxlag"] != str(rules["maxlag"]) or plan["api"] != rules["exact_api"]:
        raise SystemExit("Frozen transport endpoint or lag setting does not match scope.")
    session = age.Session(session_plan, prior)
    stop_class = prior["Stop"]
    bodies = {}
    utf8_bytes = 0
    stopped = None
    try:
        for revid, exact in unique.items():
            payload, _ = session.query("body", {**rules["query"], "revids": str(revid)})
            text, size = public_main_text(payload, exact, age, stop_class)
            utf8_bytes += size
            if utf8_bytes > rules["decoded_utf8_wikitext_total_cap_bytes"]:
                raise stop_class("verified_wikitext_cap")
            bodies[revid] = text
    except stop_class as exc:
        stopped = str(exc)

    counts = {tag:Counter(dict.fromkeys(COUNTERS, 0)) for tag in plan["cohorts"]}
    complete = len(bodies) == len(unique) and stopped is None
    verified_revisions = len(bodies)
    if complete:
        for i, (a, b) in enumerate(pairs):
            tag = "early" if i % 2 == 0 else "late"
            counts[tag].update(paired_counts(bodies[a["revid"]], bodies[b["revid"]]))
    else:
        bodies.clear()
    def gate(key):
        return complete and all(row[key] >= 2 and row["pairs_considered"] == 6
                                and row["parser_disagreement_pairs"] == 0 for row in counts.values())
    result = {
        "study": STUDY,
        "protocol_sha256": PROTOCOL_SHA256,
        "body_start_sha256": digest(start),
        "prebody_replay_sha256": contract["prebody_replay_sha256"],
        "fresh_ordered_metadata_pair_sha256": upstream["fresh_ordered_metadata_pair_sha256"],
        "publisher_declared_bytes_planned": planned_size,
        "unique_revisions_planned": len(unique),
        "unique_revisions_with_verified_public_main_bytes": verified_revisions,
        "verified_utf8_bytes": utf8_bytes,
        "body_attempts": session.attempts["body"],
        "body_response_bytes": session.body_bytes,
        "complete_exact_source_acquisition": complete,
        "source_parse_counts": counts,
        "candidate_any_membership_change_gate": gate("pairs_with_changed_section"),
        "candidate_exact_one_two_gate": gate("pairs_with_exact_one_two_change"),
        "stop_code": stopped,
        "raw_text_or_excerpt_files_written": 0,
        "requested_editor_fields": 0,
        "scope": "Development-only literal authored links within matched named source sections.",
    }
    age.write_once(args.output / "literal-membership-aggregate.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-age-dir", type=Path,
                   default=HERE.parent / "wikimedia_disambiguation_age_prefilter")
    p.add_argument("--metadata-dir", type=Path)
    p.add_argument("--output", type=Path)
    run(p.parse_args())
