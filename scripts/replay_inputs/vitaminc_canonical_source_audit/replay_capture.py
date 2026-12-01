"""Replay E151 resolution counts from the original authorized metadata capture."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

from acquire import hash_file, require
from finish import public_map

PACKAGE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def replay(capture):
    ref = PACKAGE / "receipts"
    lock = load(ref / "inventory.json")
    transport = load(ref / "transport.json")
    published = load(ref / "resolution.json")
    inventory = capture / "inventory.json"
    bodies = capture / "complete-metadata.json"
    require(hash_file(inventory) == lock["inventory_sha256"], "private source inventory mismatch")
    require(hash_file(bodies) == transport["private_complete_metadata_sha256"], "private capture digest mismatch")
    expected = load(inventory)
    captures = load(bodies)
    revisions, titles = public_map(captures, expected)
    totals = {
        "revision_resolution_counts": dict(Counter(row["status"] for row in revisions.values())),
        "reserve_resolution_counts": dict(Counter(titles[key]["status"] for key in expected["reserved_title_requests"])),
        "candidate_title_resolution_counts": dict(Counter(titles[key]["status"] for key in expected["candidate_title_requests"])),
    }
    require(all(published[key] == value for key, value in totals.items()), "resolution count replay differs")
    require(bool(totals["reserve_resolution_counts"].get("no_mainspace_page"))
            and published["stop_reason"] == "prior_alias_membership_unresolved"
            and not published["identity_map_sealed"] and not published["roster_selected"], "stopped decision differs")
    return {**totals, "verified_response_batches": len(captures), "source_decision": published["stop_reason"],
            "resolution_receipt_sha256": hash_file(ref / "resolution.json")}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.capture_dir), sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise SystemExit("E151 offline replay failed with " + type(error).__name__) from None


if __name__ == "__main__":
    main()
