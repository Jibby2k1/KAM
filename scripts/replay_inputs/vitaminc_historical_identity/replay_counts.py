"""Derive E158 semantic counts from a separately authorized metadata capture."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

from acquire import hash_file, require
from decide import create_maps, lineage_status
from prepare import load
from verify_e158 import independent_identity

PACKAGE = Path(__file__).resolve().parent


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, required=True)
    supplied = parser.parse_args().capture_dir
    receipts = PACKAGE / "receipts"
    lock = load(receipts / "execution-lock.json")
    transport = load(receipts / "transport.json")
    result = load(receipts / "resolution.json")
    for name in ("inventory.json", "exact-cache.json"):
        require(hash_file(supplied / name) == lock["private_input_commitments_sha256"][name],
                "private input differs from original capture")
    fresh_file = supplied / "captured-fresh-metadata.json"
    require(hash_file(fresh_file) == transport["fresh_capture_sha256"], "fresh response bundle differs")
    inventory, cache, fresh = (load(p) for p in (
        supplied / "inventory.json", supplied / "exact-cache.json", fresh_file))
    views = create_maps(inventory, cache, fresh)
    candidates = {key: views["revision"][key] for key in inventory["candidate_revision_requests"]}
    assert dict(Counter(v["status"] for v in candidates.values())) == result["author_revision_page_resolution"]
    assert dict(Counter(lineage_status(v, views["revision"]) for v in candidates.values())) == result["exact_parent_lineage_counts"]
    for source, target in (("candidate_title_requests", "candidate_title_identity_counts"),
                           ("reserved_title_requests", "prior_title_identity_counts"),
                           ("current_redirect_title_requests", "current_redirect_title_counts")):
        assert dict(Counter(views["title"][key]["status"] for key in inventory[source])) == result[target]
    checked = independent_identity(cache, fresh, inventory, result)
    assert checked["independently_unresolved_prior_titles"] > 0 and not result["identity_map_sealed"]
    print(json.dumps({
        **checked, "source_decision": result["source_decision"],
        "verified_fresh_batches_in_bundle": len(fresh), "reused_exact_envelopes": len(cache),
        "resolution_receipt_sha256": hash_file(receipts / "resolution.json"),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
