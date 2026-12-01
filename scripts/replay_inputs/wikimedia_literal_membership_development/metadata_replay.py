#!/usr/bin/env python3
"""Replay the registered Wikimedia source selection and seal exact fresh metadata."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys


PRIOR = {
    "result_sha256": "547e1c644fc22ccb29d80f37a10c87e7d92eefc96c702f3d8f678efe348a7bd3",
    "lock_sha256": "0f5da2d17eae1ab576cfcec84215b75af0d052c569a80b1153db872c8f611f8b",
    "runner_sha256": "7e5be677e2c80f646053a96d272a7b0c05961ec750d775c55b6d9c67d4fa374b",
}
STUDY = "kam-wikimedia-literal-membership-development-v1"
CHECKS = ("category_counts", "grouping_counts", "age_screen_counts", "endpoint_cohorts", "stage_attempts")


def read_json(file):
    return json.loads(file.read_bytes())


def check(args, age, plan, prior):
    latest_result = read_json(args.old_result)
    latest_lock = read_json(args.old_lock)
    for actual, key in ((args.old_result, "result_sha256"), (args.old_lock, "lock_sha256"),
                        (Path(age.__file__), "runner_sha256")):
        if age.digest(actual) != PRIOR[key]:
            raise SystemExit("Prior public study artifact fingerprint mismatch")
    raw = args.old_category.read_bytes()
    if age.sha256(raw).hexdigest() != plan["prior_category_response_sha256"]:
        raise SystemExit("Old category exclusion roster fingerprint mismatch")
    rows = age.category_rows(json.loads(raw), plan["prior_category_members"], prior["Stop"])
    if len(rows) != plan["prior_category_members"]:
        raise SystemExit("Old category exclusion roster count mismatch")
    return latest_result, latest_lock, rows


def run(args):
    sys.path.insert(0, str(args.prior_age_dir.resolve()))
    import age_prefilter as age

    plan = age.read_protocol()
    prior = age.import_prior(args.prior_age_dir.parent / age.PRIOR / "revision_metadata.py",
                            plan["prior_metadata_runner_sha256"])
    old_result, old_lock, old_rows = check(args, age, plan, prior)
    args.output.mkdir(mode=0o700)
    os.umask(0o077)
    started = args.output / "metadata-start.json"
    age.write_once(started, {
        "study": STUDY, "algorithm_sha256": age.digest(Path(__file__)),
        "prior_age_metadata": PRIOR,
        "started_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    new_age_lock = args.output / "selected-group-lock.json"
    exact_metadata = []

    class Capture(age.Session):
        category_seen = None

        def query(self, stage, params):
            if stage == "endpoint" and age.digest(new_age_lock) != PRIOR["lock_sha256"]:
                raise prior["Stop"]("prior_selection_commitment_changed")
            payload, h = super().query(stage, params)
            if stage == "category":
                self.category_seen = h
                if h != old_lock["category_response_sha256"]:
                    raise prior["Stop"]("prior_category_bytes_changed")
            if stage == "endpoint":
                page_id, cutoff = int(params["pageids"]), params["rvstart"]
                if params.get("rvprop") != "ids|timestamp|size|sha1":
                    raise prior["Stop"]("unexpected_endpoint_props")
                age.page_revision_rows(payload, page_id, prior["Stop"])
                status, parsed = prior["metadata"](payload, page_id, cutoff)
                if status == "complete_record":
                    raw = payload["query"]["pages"][0]["revisions"][0]
                    exact_metadata.append({
                        "pageid": page_id, "cutoff": cutoff, "revid": parsed[1], "parentid": raw["parentid"],
                        "timestamp": raw["timestamp"], "size": parsed[2], "sha1": parsed[3],
                    })
            return payload, h

    capture = Capture(plan, prior)
    report = age.audit(plan, prior, old_rows, capture, new_age_lock)
    lock_matches = new_age_lock.is_file() and age.digest(new_age_lock) == PRIOR["lock_sha256"]
    matched = {key: report[key] == old_result[key] for key in CHECKS}
    decision = lock_matches and all(matched.values()) and report["source_metadata_advance_gate"] and report["stop_code"] is None
    new_pair_sha256 = private_file_sha256 = None
    if decision:
        if len(exact_metadata) != 24:
            raise SystemExit("Matched complete replay lacks 24 metadata identities")
        pairs = [exact_metadata[i:i + 2] for i in range(0, len(exact_metadata), 2)]
        if any(a["pageid"] != b["pageid"] for a, b in pairs):
            raise SystemExit("Replayed endpoints do not form stable page pairs")
        new_pair_sha256 = age.canonical_digest(pairs)
        private = args.output / "endpoint-identities.private.json"
        age.write_once(private, pairs)
        private_file_sha256 = age.digest(private)
    output = {
        "study": STUDY,
        "prior_exact_endpoint_identities_archived": False,
        "prior_group_lock_sha256": PRIOR["lock_sha256"],
        "prior_group_lock_equal": lock_matches,
        "prior_category_bytes_equal": capture.category_seen == old_lock["category_response_sha256"],
        "fresh_category_response_sha256": capture.category_seen,
        "prior_count_fields_equal": matched,
        "replayed_endpoint_cohorts": report["endpoint_cohorts"],
        "stage_attempts": report["stage_attempts"],
        "attempts_total": report["attempts_total"],
        "stop_code": report["stop_code"],
        "registered_metadata_replay_gate": decision,
        "fresh_ordered_metadata_pair_sha256": new_pair_sha256,
        "private_endpoint_file_sha256": private_file_sha256,
        "fresh_endpoint_pairs": len(exact_metadata) // 2 if decision else 0,
        "metadata_start_sha256": age.digest(started),
        "metadata_runner_sha256": age.digest(Path(__file__)),
        "wikitext_requests": 0,
        "editor_field_requests": 0,
    }
    age.write_once(args.output / "prebody-seal.json", output)
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("prior-age-dir", "old-lock", "old-result", "old-category", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    run(parser.parse_args())
