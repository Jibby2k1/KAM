"""Verify the exact E151 historical package and its stopped source decision."""
from hashlib import sha256
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parent
ORIGINAL = {
    "receipts/inventory.json": "b4ebf433a359bc87c40d9805fca4e91ad4a815567baa687754a5e00a84a7447f",
    "receipts/execution-lock.json": "5a985700b27940052979045900da9685ccfd0744eb03207af536a7efbb8482e9",
    "receipts/transport.json": "9cdea7a1f90c8ee511b3c6975a206f8325024d678778d2778f43e0db7a45819f",
    "receipts/resolution.json": "01e6b6fdb0c3f7138ee0320d21358b0e1f4f27de0bd4e0a862924fa4da8588b2",
    "receipts/verified-receipt.json": "43c0532c5d4c316f9530a09714e11939a350c2d8955e5985af84aaa525c6dc91",
    "receipts/alias-readback.json": "4128bb4f6a95f8573edf8bfead92514d76237c3d93fcd8808c5d1f577e933aca",
}
DOCS = {
    "EXECUTION.md", "FOLLOW_UP.md", "README.md", "acquire.py", "finish.py",
    "inventory.py", "replay_capture.py", "verify_public.py", "verify_receipt.py",
    *ORIGINAL.keys(),
    *("receipts/" + name + ".json" for name in (
        "identity-fixtures", "identity-verifier-lock", "revision-metadata",
        "screen-metadata", "screen-reserve-ambiguity",
    )),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def receipt(name):
    return json.loads((ROOT / "receipts" / f"{name}.json").read_bytes())


def main():
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() or p.is_symlink()}
    require(actual == DOCS | {"SHA256SUMS"}, "unexpected public file")
    require(all(not (ROOT / file).is_symlink() for file in actual), "unexpected package symlink")
    seen = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        checksum, sep, path = line.partition("  ")
        require(sep and path in DOCS and path not in seen, "unexpected checksum path")
        require(checksum == digest(path), "checksum mismatch")
        payload = (ROOT / path).read_text()
        require(not re.search(r"https?://en\.wikipedia\.org/wiki/[^\s)\"']+", payload), "source article URL found")
        require(not re.search(r"(?i)[?&](?:pageids?|revids?|oldid)=\d+", payload), "literal API identity found")
        seen.add(path)
    require(seen == DOCS, "checksum coverage incomplete")
    for path, sha in ORIGINAL.items():
        require(digest(path) == sha, "historical receipt digest mismatch")
    for path, sha in receipt("execution-lock")["file_commitments"].items():
        require(digest(path) == sha, "execution commitment mismatch")
    stage = receipt("transport")
    result = receipt("resolution")
    checked = receipt("verified-receipt")
    aliases = receipt("alias-readback")
    require(stage["network_attempts"] == stage["valid_response_batches"] == 790
            and stage["transport_status"] == {"ok": 790}
            and stage["planned_transport_screen_batches"] == 40
            and stage["network_attempts"] < stage["frozen_request_ceiling"] == 1200
            and stage["timing_seconds"] == 794.585 < stage["frozen_walltime_seconds"] == 2700
            and stage["required_metadata_transport_complete"], "wrong transport outcome")
    require(checked["validated_cache_response_commitments"] == 790
            and result["transport_receipt_sha256"] == checked["transport_receipt_sha256"] == digest("receipts/transport.json")
            and checked["resolution_receipt_sha256"] == digest("receipts/resolution.json"), "transport verification mismatch")
    require(result["reserve_resolution_counts"] == {"no_mainspace_page": 22589, "resolved": 6388}
            and result["revision_resolution_counts"] == {"explicit_unavailable": 5, "resolved": 7703}
            and result["candidate_title_resolution_counts"] == {"no_mainspace_page": 355, "resolved": 2326},
            "wrong source identity coverage")
    require(aliases["unresolved_prior_reservation_explanation_counts"] ==
            {"official_missing_title": 22588, "page_outside_mainspace": 1}
            and aliases["unresolved_prior_titles_matching_official_candidate_current_title_after_folding"] == 94
            and aliases["unresolved_prior_titles_matching_candidate_title_after_folding"] == 72,
            "wrong independent semantic readback")
    require(result["stop_reason"] == "prior_alias_membership_unresolved"
            and not result["identity_map_sealed"] and not result["roster_selected"],
            "wrong failed source gate")
    print("E151 package verified. Transport completed and prior reservation identity gate stopped the study.")


if __name__ == "__main__":
    main()
