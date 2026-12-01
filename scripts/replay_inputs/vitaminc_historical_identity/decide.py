"""Reconstruct E158 parent lineage and article independence from sealed metadata."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import json

from acquire import ROOT, exclusive, hash_file, require, serialized
from graph import build_components, fixture, revision_batch, select, title_batch, fold_title
from prepare import load


def is_valid_clock(value):
    if not isinstance(value, str) or not value.endswith("Z"):
        return None
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return timestamp


def lineage_status(candidate, available):
    if candidate["status"] != "resolved":
        return "author_revision_unavailable"
    parent_key = candidate.get("parent_id")
    if type(parent_key) is not int or parent_key <= 0:
        return "parent_not_attested"
    parent = available.get(parent_key)
    if parent is None or parent["status"] != "resolved":
        return "parent_revision_unavailable"
    if parent["page_id"] != candidate["page_id"]:
        return "parent_on_other_article"
    timestamp = is_valid_clock(candidate["timestamp"])
    prior_time = is_valid_clock(parent["timestamp"])
    if timestamp is None or prior_time is None or prior_time >= timestamp:
        return "parent_time_not_strictly_earlier"
    return "verified_earlier_same_article_parent"


def create_maps(inventory, cache, fresh):
    output = {"revision": {}, "title": {}}
    for event in [*cache, *fresh]:
        kind = event["kind"]
        parser = revision_batch if kind == "revision" else title_batch
        found = parser(event, event["response"]["query"])
        exact = event.get("authorized_literal_inputs", event["inputs"])
        for key in exact:
            require(key in found and key not in output[kind], "metadata key not literal or repeated")
            output[kind][key] = found[key]
    for kind, entered in output.items():
        require(set(inventory["required_by_kind"][kind]) == entered.keys(), "required metadata disposition missing")
    return output


def check_generated():
    fixture()
    good = {"status": "resolved", "page_id": 201, "parent_id": 11, "timestamp": "2019-08-25T00:00:01Z"}
    parent = {"status": "resolved", "page_id": 201, "timestamp": "2019-08-25T00:00:00Z"}
    require(lineage_status(good, {11: parent}) == "verified_earlier_same_article_parent", "lineage fixture failed")
    require(lineage_status(good, {11: {**parent, "page_id": 203}}) == "parent_on_other_article", "page guard fixture failed")
    require(lineage_status(good, {11: {**parent, "timestamp": good["timestamp"]}}) ==
            "parent_time_not_strictly_earlier", "time guard fixture failed")
    require(lineage_status(good, {}) == "parent_revision_unavailable", "parent presence fixture failed")


def main():
    check_generated()
    path = ROOT / "receipts" / "execution-lock.json"
    lock = load(path)
    for filename, sha in lock["code_commitments_sha256"].items():
        require(hash_file(ROOT / filename) == sha, "source code changed after capture")
    for filename, sha in lock["private_input_commitments_sha256"].items():
        require(hash_file(ROOT / "private" / filename) == sha, "metadata input changed after capture")
    receipt_path = ROOT / "receipts" / "transport.json"
    transport = load(receipt_path)
    require(transport["official_metadata_transport_complete"], "source identity requires complete transport")
    require(transport["execution_lock_sha256"] == hash_file(path), "wrong transport commitment")
    fresh_path = ROOT / "private" / "captured-fresh-metadata.json"
    require(hash_file(fresh_path) == transport["fresh_capture_sha256"], "wrong fresh metadata capture")
    inventory = load(ROOT / "private" / "inventory.json")
    maps = create_maps(inventory, load(ROOT / "private" / "exact-cache.json"), load(fresh_path))
    revisions, aliases = maps["revision"], maps["title"]
    original = {rid: revisions[rid] for rid in inventory["candidate_revision_requests"]}
    lineage = {rid: lineage_status(info, revisions) for rid, info in original.items()}
    statuses = Counter(lineage.values())
    reserve = inventory["reserved_title_requests"]
    prior_status = Counter(aliases[t]["status"] for t in reserve)
    candidate_status = Counter(aliases[t]["status"] for t in inventory["candidate_title_requests"])
    live_redirects = Counter(aliases[t]["status"] for t in inventory["current_redirect_title_requests"])
    articles = {fold_title(info["page_title"]) for info in original.values() if info.get("page_title")}
    unresolved = {title for title in reserve if aliases[title]["status"] != "resolved"}

    result = {
        "transport_receipt_sha256": hash_file(receipt_path), "execution_lock_sha256": hash_file(path),
        "author_revision_page_resolution": dict(Counter(v["status"] for v in original.values())),
        "exact_parent_lineage_counts": dict(statuses),
        "candidate_title_identity_counts": dict(candidate_status),
        "prior_title_identity_counts": dict(prior_status), "current_redirect_title_counts": dict(live_redirects),
        "unresolved_prior_titles_matching_candidate_current_titles_after_folding":
            sum(fold_title(title) in articles for title in unresolved),
        "official_metadata_capture_complete": True,
        "identity_map_sealed": False, "roster_selected": False,
        "source_decision": "prior_alias_membership_unresolved" if unresolved else None,
    }

    if not unresolved:
        map_path = ROOT / "private" / "canonical-identity-map.json"
        exclusive(map_path, serialized(maps))
        result["identity_map_sealed"] = True
        result["private_identity_map_sha256"] = hash_file(map_path)
        rows = inventory["candidate_rows"]
        for row in rows:
            row["parent_link_verified"] = lineage[row["author_revision"]] == "verified_earlier_same_article_parent"
        pools, graph, reserved = build_components(rows, original, aliases, reserve)
        roster, capacity = select(rows, pools, reserved)
        result["component_counts"] = graph
        result["source_capacity"] = capacity
        can_select = all(row["passed"] for row in capacity.values())
        if can_select:
            roster_path = ROOT / "private" / "sealed-source-pair-metadata.json"
            exclusive(roster_path, serialized(roster))
            result["roster_selected"] = True
            result["private_roster_sha256"] = hash_file(roster_path)
            result["source_decision"] = "canonical_article_and_lineage_gate_passed"
        else:
            result["source_decision"] = "canonical_source_capacity_floor_missed"
    exclusive(ROOT / "receipts" / "resolution.json", serialized(result))
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--fixture"]:
        check_generated()
        print("E158 exact metadata and lineage fixtures passed")
    else:
        main()
