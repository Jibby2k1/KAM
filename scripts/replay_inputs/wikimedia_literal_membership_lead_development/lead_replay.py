#!/usr/bin/env python3
"""Run the locked whole-page lead analysis on the same 20 verified revisions."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
PROTOCOL = "c8896aef6d76ee4372426dd2b37907ec6d16f7618e695c785e2f8b3960bdc20a"
STATES = (
    "exact_one_to_two", "exact_two_to_one", "other_change", "unchanged",
    "unmatched_literal_cue", "unresolved_or_missing_positive_lead", "parser_disagreement",
)
COUNT_FIELDS = ("pairs_considered", *STATES, "qualified_complete_lists_paired",
                "additions_anchoring_prior_absence", "removals_anchoring_later_absence")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def contract():
    path = HERE / "protocol.json"
    if digest(path) != PROTOCOL:
        raise SystemExit("The lead-only development protocol differs from the signed scope.")
    return load(path)


def sources(repo, locked):
    replay = repo / "scripts" / "replay_inputs"
    previous = replay / "wikimedia_literal_membership_development"
    prospect = replay / "wikimedia_literal_membership_lead_prospective"
    age = replay / "wikimedia_disambiguation_age_prefilter"
    result_prior = repo / "results/general_benchmarks_evidence_loss/ld-wikimedia-literal-membership-development.json"
    pins = {
        "previous_named_group_result_sha256": result_prior,
        "previous_body_verifier_sha256": previous / "acquire_and_compare.py",
        "previous_body_protocol_sha256": previous / "body-protocol.json",
        "previous_strict_parser_sha256": previous / "literal_membership.py",
        "prospect_sha256": prospect / "prospect.json",
        "lead_parser_sha256": prospect / "check_generated_lead.py",
    }
    if any(digest(destination) != locked[name] for name, destination in pins.items()):
        raise SystemExit("A prior receipt or parser has changed.")
    return previous, prospect, age


def module_setup(repo, plan):
    previous, prospect, age_dir = sources(repo, plan["source_replay"])
    sys.path[:0] = [str(path.resolve()) for path in (previous, prospect, age_dir)]
    import acquire_and_compare as development
    import age_prefilter as age
    import check_generated_lead as lead
    import fixtures
    import literal_membership as strict

    if digest(Path(age.__file__)) != development.PRIOR["runner_sha256"]:
        raise SystemExit("Official transport source pin mismatch.")
    age_plan = age.read_protocol()
    prior = age.import_prior(age_dir.parent / age.PRIOR / "revision_metadata.py",
                            age_plan["prior_metadata_runner_sha256"])
    fixtures.check(age, prior["Stop"])
    lead.fixture(strict)
    return development, age, age_plan, prior, lead, strict


def new_counts():
    return Counter(dict.fromkeys(COUNT_FIELDS, 0))


def gate(counts, complete, include_other):
    return complete and all(
        c["parser_disagreement"] == 0 and c["pairs_considered"] == 6
        and c["exact_one_to_two"] + c["exact_two_to_one"] + (c["other_change"] if include_other else 0) >= 2
        for c in counts.values()
    )


def run(args):
    lock = contract()
    dev, age, age_plan, prior, lead, strict = module_setup(args.repo, lock)
    if args.metadata_dir is None and args.output is None:
        print("Generated immutable-body and independent lead-parser fixtures passed.")
        return
    if args.metadata_dir is None or args.output is None:
        raise SystemExit("Provide both the private sealed metadata directory and a new output directory.")

    src, policy = lock["source_replay"], lock["pacing"]
    body_contract = dev.protocol()
    inputs, metadata = dev.sealed_records(args.metadata_dir, age, body_contract)
    unique = dev.deduplicate(inputs, age_plan)
    if digest(args.metadata_dir / "prebody-seal.json") != src["prebody_replay_sha256"]:
        raise SystemExit("The previously retained exact revision manifest has changed.")
    if metadata["fresh_ordered_metadata_pair_sha256"] != src["endpoint_pair_sha256"]:
        raise SystemExit("Ordered source identity differs from the lead-only scope.")
    transport = body_contract["acquisition"]
    if transport["maxlag"] != policy["maxlag"] or age_plan["api"] != transport["exact_api"]:
        raise SystemExit("The official endpoint or maxlag pin differs.")
    size_planned = sum(exact["size"] for exact in unique.values())
    if (len(inputs) != src["exact_pairs"] or len(unique) != src["exact_unique_revision_bodies"]
            or size_planned != src["exact_publisher_declared_utf8_bytes"]
            or size_planned > policy["cap_raw_verified_wikitext_bytes"]):
        raise SystemExit("The locked pair, revision or content cap does not pass.")

    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    started = args.output / "started.json"
    age.write_once(started, {
        "study": lock["study"], "protocol_sha256": PROTOCOL, "runner_sha256": digest(Path(__file__)),
        "started_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verified_pair_commitment_before_retrieval": src["endpoint_pair_sha256"],
        "planned_revisions": len(unique), "planned_wikitext_utf8_bytes": size_planned,
        "metadata_discovery_attempts": 0, "body_attempts_before_freeze": 0,
    })
    stop = prior["Stop"]
    session = age.Session({
        **age_plan,
        "pacing": {
            **age_plan["pacing"], "stage_attempt_caps": {"body": len(unique)}, "total_attempt_cap": len(unique),
            "min_seconds_after_previous_end": policy["min_seconds_after_previous_end"],
            "per_body_bytes": policy["cap_response_wire_and_decoded_json_bytes"],
            "total_wire_bytes": policy["cap_total_wire_body_bytes"],
            "total_decoded_bytes": policy["cap_total_decoded_json_bytes"],
        },
    }, prior)
    bodies = {}
    total = 0
    stopped = None
    try:
        for revid, exact in unique.items():
            payload, _ = session.query("body", {**transport["query"], "revids": str(revid)})
            body, n = dev.public_main_text(payload, exact, age, stop)
            if total + n > policy["cap_raw_verified_wikitext_bytes"]:
                raise stop("verified_wikitext_cap")
            bodies[revid] = body
            total += n
    except stop as exc:
        stopped = str(exc)

    good = len(bodies)
    complete = stopped is None and good == len(unique)
    counts = {tag: new_counts() for tag in ("early", "late")}
    if complete:
        for i, (left, right) in enumerate(inputs):
            c = counts["early" if i % 2 == 0 else "late"]
            status, absence = lead.lead_result(bodies[left["revid"]], bodies[right["revid"]], strict)
            c["pairs_considered"] += 1
            c[status] += 1
            if absence is not None:
                c["qualified_complete_lists_paired"] += 1
                c["additions_anchoring_prior_absence"] += absence[0]
                c["removals_anchoring_later_absence"] += absence[1]
    bodies.clear()
    report = {
        "study": lock["study"], "protocol_sha256": PROTOCOL, "start_receipt_sha256": digest(started),
        "previous_named_group_result_sha256": src["previous_named_group_result_sha256"],
        "replayed_exact_endpoint_pair_sha256": src["endpoint_pair_sha256"],
        "unique_revisions_planned": len(unique), "unique_revisions_verified": good,
        "publisher_declared_utf8_bytes_planned": size_planned, "verified_utf8_bytes": total,
        "body_attempts": session.attempts["body"], "body_response_bytes": session.body_bytes,
        "metadata_discovery_attempts": 0, "requested_editor_fields": 0,
        "raw_text_or_excerpt_files_written": 0, "complete_exact_source_acquisition": complete,
        "cohorts": counts, "candidate_exact_one_two_gate": gate(counts, complete, False),
        "candidate_any_membership_change_gate": gate(counts, complete, True), "stop_code": stopped,
        "scope": "Exact dated literal membership in a verified complete whole-page authored lead roster.",
    }
    age.write_once(args.output / "aggregate.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[2])
    parser.add_argument("--metadata-dir", type=Path)
    parser.add_argument("--output", type=Path)
    run(parser.parse_args())
