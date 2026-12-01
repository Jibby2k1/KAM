"""Independently verify E151 count-only receipts and private response commitments."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import json

from acquire import ROOT, MAX_ATTEMPTS, MAX_SECONDS, digest_raw, exclusive, hash_file, plan, query, require, serialized


def main():
    run = ROOT / "receipts"
    private = ROOT / "private"
    journal = private / "attempts.jsonl"
    executed = json.loads((run / "transport.json").read_bytes())
    lock = json.loads((run / "execution-lock.json").read_bytes())
    source = json.loads((run / "inventory.json").read_bytes())
    inventoried = private / "inventory.json"
    require(source["inventory_sha256"] == hash_file(inventoried), "frozen inventory digest mismatch")
    for name, expected in lock["file_commitments"].items():
        require(expected == hash_file(ROOT / name), "pre-network execution file digest mismatch")

    wall = executed["timing_seconds"]
    require(wall <= MAX_SECONDS + 0.5, "capture exceeded the frozen wall-time check")
    require(executed["execution_lock_sha256"] == hash_file(run / "execution-lock.json"),
            "wrong transport plan commitment")
    require(executed["private_attempt_journal_sha256"] == hash_file(journal), "wrong attempt journal commitment")
    inventory = json.loads(inventoried.read_bytes())
    screen, remainder = plan(inventory)
    require(lock["primary_plan_sha256"] == digest_raw(serialized([*screen, *remainder])),
            "original batch plan digest differs")
    intended = {digest_raw(query(kind, keys).encode()): (kind, len(keys)) for kind, keys in [*screen, *remainder]}
    rows = [json.loads(row) for row in journal.read_bytes().splitlines()]
    require(len(rows) == executed["network_attempts"] <= MAX_ATTEMPTS, "request count verification failed")

    known_events = defaultdict(list)
    valid_receipts = set()
    for row in rows:
        key = row["request_sha256"]
        require(datetime.fromisoformat(row["time_utc"]) >= datetime.fromisoformat(executed["capture_started_utc"]),
                "request timestamp precedes capture")
        if key in intended:
            require(intended[key] == (row["type"], row["inputs"]), "request journal differs from sealed plan")
        known_events[key].append(row["attempt"])
        if row["status"] != "ok":
            continue
        valid_receipts.add(key)
        cache = json.loads((private / "cache" / f"{key}.json").read_bytes())
        require(cache["request_sha256"] == key and cache["capture_started_utc"] == executed["capture_started_utc"],
                "cache capture does not match request")
        require(digest_raw(cache["body"].encode()) == cache["body_sha256"] == row["body_sha256"],
                "cache response digest mismatch")

    require(all(attempts == [1] or attempts == [1, 2] for attempts in known_events.values()),
            "individual request retry ceiling exceeded")
    require(dict(Counter(row["status"] for row in rows)) == executed["transport_status"],
            "transport status frequencies mismatch")
    require(len(valid_receipts) == executed["valid_response_batches"], "valid batch count mismatch")

    downstream_file = run / "resolution.json"
    downstream = json.loads(downstream_file.read_bytes()) if downstream_file.exists() else None
    if downstream is not None:
        require(executed["required_metadata_transport_complete"], "identity processing ran with incomplete transport")
        require(downstream["transport_receipt_sha256"] == hash_file(run / "transport.json"),
                "identity check refers to another transport receipt")
        meta = json.loads((run / "identity-verifier-lock.json").read_bytes())
        require(meta["identity_script_sha256"] == downstream["identity_verifier_sha256"] == hash_file(ROOT / "finish.py"),
                "identity verifier digest mismatch")
    expected_seal = bool(downstream and downstream["identity_map_sealed"])
    expected_roster = bool(downstream and downstream["roster_selected"])
    require((private / "identity-map.json").exists() == expected_seal, "identity custody differs from receipt")
    require((private / "selected-pair-keys.json").exists() == expected_roster, "roster custody differs from receipt")
    out = {
        "transport_receipt_sha256": hash_file(run / "transport.json"),
        "resolution_receipt_sha256": hash_file(downstream_file) if downstream is not None else None,
        "network_attempts_verified": len(rows),
        "validated_cache_response_commitments": len(valid_receipts),
        "transport_complete": executed["required_metadata_transport_complete"],
        "identity_map_sealed": expected_seal,
        "roster_selected": expected_roster,
    }
    exclusive(run / "verified-receipt.json", serialized(out))
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
