"""Stage E158 metadata requests and bind exact E151 cached provenance."""
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit
from unicodedata import normalize
import json

from acquire import ROOT, build_batches, digest_raw, exclusive, full_screen, hash_file, query, require, serialized
from graph import revision_batch

E151 = ROOT.parent / "vitaminc_canonical_capacity_v2"
EXPECTED = {
    "receipts/verified-receipt.json": "43c0532c5d4c316f9530a09714e11939a350c2d8955e5985af84aaa525c6dc91",
    "receipts/local-reservation-provenance.json": "19e26788952cb4f807fafb5d53df1babb909564e41f1a09d1c16f7fe8a8ce92a",
    "receipts/resolution.json": "01e6b6fdb0c3f7138ee0320d21358b0e1f4f27de0bd4e0a862924fa4da8588b2",
}
FILE_KEYS = ("PROTOCOL.md", "prepare.py", "acquire.py", "graph.py", "capture.py", "decide.py")


def load(path):
    return json.loads(path.read_bytes())


def title_key(raw):
    if raw.startswith(("https://", "http://")):
        parsed = urlsplit(raw)
        require(parsed.hostname == "en.wikipedia.org" and parsed.path.startswith("/wiki/"),
                "source title URL outside authorized scope")
        raw = unquote(parsed.path[6:])
    return normalize("NFC", raw.replace("_", " ").strip())


def priorities(kind, value):
    return digest_raw(f"E158-new-metadata-v1/{kind}\0{value}".encode())


def original_cache(transport):
    old_meta = E151 / "private" / "complete-metadata.json"
    journal = E151 / "private" / "attempts.jsonl"
    require(hash_file(old_meta) == transport["private_complete_metadata_sha256"], "E151 capture digest differs")
    require(hash_file(journal) == transport["private_attempt_journal_sha256"], "E151 journal digest differs")
    ledger = {event["request_sha256"]: event for event in [json.loads(x) for x in journal.read_bytes().splitlines()]
              if event["status"] == "ok"}
    stored = []
    for event in load(old_meta):
        kind, inputs = event["kind"], event["inputs"]
        signed_request = digest_raw(query(kind, inputs).encode())
        old = load(E151 / "private" / "cache" / f"{signed_request}.json")
        raw = old["body"].encode()
        response_sha = digest_raw(raw)
        require(event["response"] == json.loads(raw) and old["request_sha256"] == signed_request
                and old["capture_started_utc"] == transport["capture_started_utc"]
                and old["body_sha256"] == ledger[signed_request]["body_sha256"] == response_sha,
                "E151 request or response failed exact cache replay")
        stored.append({**event, "request_sha256": signed_request, "response_sha256": response_sha})
    require(len(stored) == 790 == len(ledger), "E151 cache coverage differs")
    return stored


def main():
    for name, expected in EXPECTED.items():
        require(hash_file(E151 / name) == expected, "E151 prior provenance changed")
    recovery = load(ROOT / "receipts" / "local-reservation-provenance.json")
    require(hash_file(ROOT / "receipts" / "local-reservation-provenance.json") ==
            EXPECTED["receipts/local-reservation-provenance.json"], "local audit receipt changed")
    spelling_map = ROOT / "private" / "prior-reservation-spellings.json"
    require(hash_file(spelling_map) == recovery["prior_cased_lookup_map_sha256"], "restored spellings changed")
    previous_reservation_keys = set(load(spelling_map))
    wanted_prior = sorted({title_key(value) for spellings in load(spelling_map).values() for value in spellings})
    require(len(previous_reservation_keys) == len(wanted_prior) == 28977, "restored reservation coverage differs")

    old_inventory_file = E151 / "private" / "inventory.json"
    inv_ref = load(E151 / "receipts" / "inventory.json")
    require(hash_file(old_inventory_file) == inv_ref["inventory_sha256"], "E151 candidate source inventory differs")
    old_inventory = load(old_inventory_file)
    require(set(old_inventory["reserved_title_requests"]) == previous_reservation_keys, "prior key universe changed")
    source_rows = old_inventory["candidate_rows"]
    required_revisions = set(old_inventory["candidate_revision_requests"])
    author_titles = set(old_inventory["candidate_title_requests"])
    transport = load(E151 / "receipts" / "transport.json")
    require(transport["network_attempts"] == 790 and transport["required_metadata_transport_complete"],
            "different E151 capture cannot be reused")
    require(load(E151 / "receipts" / "verified-receipt.json")["transport_receipt_sha256"] ==
            hash_file(E151 / "receipts" / "transport.json"), "E151 transport commitment differs")
    replay = original_cache(transport)

    author_info = {}
    for event in replay:
        if event["kind"] == "revision":
            author_info.update(revision_batch(event, event["response"]["query"]))
    require(author_info.keys() == required_revisions, "candidate cache did not resolve the exact inventory shape")
    parents = {row["parent_id"] for row in author_info.values()
               if row["status"] == "resolved" and type(row["parent_id"]) is int and row["parent_id"] > 0}
    live_redirects = {row["page_title"] for row in author_info.values() if row.get("page_redirect")}
    required_titles = set(wanted_prior) | author_titles | live_redirects
    required_all_revision_values = required_revisions | parents
    required_by_kind = {"title": required_titles, "revision": required_all_revision_values}
    require(all("|" not in value and all(ord(c) >= 32 for c in value) for value in required_titles),
            "actual title inventory contains a non-encodable API input")
    exact_cache = []
    cache_values = {"title": set(), "revision": set()}
    for event in replay:
        literal_inputs = set(event["inputs"]) & required_by_kind[event["kind"]]
        if not literal_inputs:
            continue
        require(not cache_values[event["kind"]] & literal_inputs, "exact cached input surfaces overlap")
        cache_values[event["kind"]].update(literal_inputs)
        cached = {**event, "authorized_literal_inputs": sorted(literal_inputs)}
        exact_cache.append(cached)
    pending = {kind: sorted(wanted - cache_values[kind], key=lambda value: priorities(kind, value))
               for kind, wanted in required_by_kind.items()}
    screen_r, remaining_r = full_screen(build_batches("revision", pending["revision"]))
    screen_t, remaining_t = full_screen(build_batches("title", pending["title"]))
    screen = [x for pair in zip(screen_r, screen_t) for x in pair]
    rest = [*remaining_r, *remaining_t]
    require(len(screen) + len(rest) < 1200, "planned fresh batches exceed the frozen request limit")

    inventory = {
        "candidate_rows": source_rows, "candidate_title_requests": sorted(author_titles),
        "reserved_title_requests": wanted_prior, "candidate_revision_requests": sorted(required_revisions),
        "parent_revision_requests": sorted(parents), "current_redirect_title_requests": sorted(live_redirects),
        "required_by_kind": {key: sorted(v) for key, v in required_by_kind.items()},
    }
    for fn, obj in (("inventory.json", inventory), ("exact-cache.json", exact_cache), ("request-plan.json", {
        "screen": screen, "remaining": rest,
    })):
        exclusive(ROOT / "private" / fn, serialized(obj))
    receipt = {
        "cased_reservation_count": len(wanted_prior), "candidate_archive_title_count": len(author_titles),
        "unique_current_redirect_title_count": len(live_redirects), "candidate_revision_count": len(required_revisions),
        "unique_parent_revision_count": len(parents), "prior_capture_started_utc": transport["capture_started_utc"],
        "reused_exact_query_envelopes": len(exact_cache), "reused_literal_inputs_by_kind": {
            kind: len(v) for kind, v in cache_values.items()},
        "fresh_literal_inputs_by_kind": {kind: len(v) for kind, v in pending.items()},
        "fresh_screen_batches": len(screen), "fresh_batches": len(screen) + len(rest),
        "source_E151_transport_sha256": hash_file(E151 / "receipts" / "transport.json"),
        "source_E151_inventory_sha256": hash_file(old_inventory_file),
        "source_local_provenance_sha256": EXPECTED["receipts/local-reservation-provenance.json"],
        "code_commitments_sha256": {name: hash_file(ROOT / name) for name in FILE_KEYS},
        "private_input_commitments_sha256": {name: hash_file(ROOT / "private" / name) for name in (
            "inventory.json", "exact-cache.json", "request-plan.json", "prior-reservation-spellings.json",
        )},
    }
    exclusive(ROOT / "receipts" / "execution-lock.json", serialized(receipt))
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
