"""Verify E158 official request commitments, identity and chronology counts."""
from collections import Counter
from pathlib import Path
import json
import re

from acquire import ROOT, digest_raw, exclusive, hash_file, query, require, serialized
from prepare import load

CLOCK = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")


def fresh_commitments(lock, report, fresh):
    old_verified = load(ROOT.parent / "vitaminc_canonical_capacity_v2" / "receipts" / "verified-receipt.json")
    require(old_verified["transport_receipt_sha256"] == lock["source_E151_transport_sha256"],
            "wrong prior cache receipt")
    require(report["network_attempts"] <= 1200 and report["timing_seconds"] <= 2700.5,
            "transport limit exceeded")
    journal = ROOT / "private" / "attempts.jsonl"
    require(hash_file(journal) == report["journal_sha256"], "fresh request journal digest differs")
    events = [json.loads(raw) for raw in journal.read_bytes().splitlines()]
    require(len(events) == report["network_attempts"], "fresh request counts differ")
    frequencies = Counter(row["status"] for row in events)
    require(dict(frequencies) == report["transport_status"], "fresh transport status frequencies differ")
    by_request = {}
    for entry in events:
        entered = by_request.setdefault(entry["request_sha256"], [])
        entered.append(entry["attempt"])
        require(entered in ([1], [1, 2]), "fresh request retry cap differs")
    admitted = {entry["request_sha256"]: entry for entry in events if entry["status"] == "ok"}
    require(len(admitted) == report["validated_fresh_response_batches"] == len(fresh),
            "fresh success envelope count differs")
    for entry in fresh:
        key = digest_raw(query(entry["kind"], entry["inputs"]).encode())
        cache_file = ROOT / "private" / "cache" / (key + ".json")
        cached = load(cache_file)
        raw = cached["body"].encode()
        require(cached["capture_started_utc"] == report["capture_started_utc"]
                and cached["request_sha256"] == key and json.loads(raw) == entry["response"]
                and digest_raw(raw) == cached["body_sha256"] == admitted[key]["body_sha256"],
                "fresh cache response differs from exact official response")
    return len(admitted)


def title_ids(q, wanted):
    equivalence = {}
    for group in ("normalized", "converted", "redirects"):
        equivalence.update({alias["from"]: alias["to"] for alias in q.get(group, ())})
    author_pages = {item["title"]: item["pageid"] for item in q.get("pages", ())
                    if item.get("ns") == 0 and item.get("pageid", 0) > 0}
    verified = set()
    for key in wanted:
        final = key
        for _ in range(len(equivalence) + 1):
            if final not in equivalence:
                if final in author_pages:
                    verified.add(key)
                break
            final = equivalence[final]
    return verified


def independent_identity(old, fresh, inventory, resolution):
    approved_reserve = set(inventory["reserved_title_requests"])
    resolved_reserve = set()
    revisions = {}
    for entry in [*old, *fresh]:
        payload = entry["response"]["query"]
        literal = set(entry.get("authorized_literal_inputs", entry["inputs"]))
        require(literal <= set(entry["inputs"]), "reused inputs were not in the exact original request")
        if entry["kind"] == "title":
            resolved_reserve.update(title_ids(payload, literal & approved_reserve))
            continue
        for page in payload.get("pages", ()):
            if page.get("ns") != 0 or page.get("pageid", 0) <= 0:
                continue
            for revision in page.get("revisions", ()):
                key = revision["revid"]
                require(revision.keys() <= {"revid", "parentid", "timestamp"}, "unexpected revision data fields")
                if key in literal:
                    require(key not in revisions, "repeated official revision key")
                    revisions[key] = (page["pageid"], revision.get("parentid"), revision.get("timestamp"))

    linked = 0
    for child in inventory["candidate_revision_requests"]:
        if (edition := revisions.get(child)) is None:
            continue
        if (parent := revisions.get(edition[1])) is None:
            continue
        if edition[0] != parent[0]:
            continue
        newer, older = edition[2], parent[2]
        if isinstance(newer, str) and isinstance(older, str) and CLOCK.fullmatch(newer) and CLOCK.fullmatch(older):
            linked += older < newer
    require(linked == resolution["exact_parent_lineage_counts"]["verified_earlier_same_article_parent"],
            "independent parent chronology count differs")
    require(len(resolved_reserve) == resolution["prior_title_identity_counts"]["resolved"]
            and len(approved_reserve - resolved_reserve) ==
            sum(n for k, n in resolution["prior_title_identity_counts"].items() if k != "resolved"),
            "independent reservation counts differ")
    return {
        "independently_resolved_prior_titles": len(resolved_reserve),
        "independently_unresolved_prior_titles": len(approved_reserve - resolved_reserve),
        "independently_verified_earlier_same_article_parents": linked,
    }


def main():
    receipts = ROOT / "receipts"
    lock_file = receipts / "execution-lock.json"
    lock = load(lock_file)
    for filename, sha in lock["code_commitments_sha256"].items():
        require(hash_file(ROOT / filename) == sha, "sealed code mismatch")
    for filename, sha in lock["private_input_commitments_sha256"].items():
        require(hash_file(ROOT / "private" / filename) == sha, "sealed identity input mismatch")
    transport = load(receipts / "transport.json")
    require(transport["execution_lock_sha256"] == hash_file(lock_file), "wrong sealed transport source")
    fresh_file = ROOT / "private" / "captured-fresh-metadata.json"
    require(hash_file(fresh_file) == transport["fresh_capture_sha256"], "wrong fresh capture digest")
    fresh = load(fresh_file)
    fresh_count = fresh_commitments(lock, transport, fresh)
    decision = receipts / "resolution.json"
    data = {
        "fresh_response_commitments_verified": fresh_count,
        "transport_receipt_sha256": hash_file(receipts / "transport.json"),
        "resolution_receipt_sha256": hash_file(decision) if decision.exists() else None,
        "transport_complete": transport["official_metadata_transport_complete"],
    }
    if decision.exists():
        source = load(decision)
        require(transport["official_metadata_transport_complete"], "source evidence ran without complete transport")
        require((ROOT / "private" / "canonical-identity-map.json").exists() == source["identity_map_sealed"]
                and (ROOT / "private" / "sealed-source-pair-metadata.json").exists() == source["roster_selected"],
                "identity custody output differs")
        data.update(independent_identity(load(ROOT / "private" / "exact-cache.json"), fresh,
                                         load(ROOT / "private" / "inventory.json"), source))
    else:
        require(not transport["official_metadata_transport_complete"], "complete transport still lacks a source decision")
    exclusive(receipts / "verified-run.json", serialized(data))
    print(json.dumps(data, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
