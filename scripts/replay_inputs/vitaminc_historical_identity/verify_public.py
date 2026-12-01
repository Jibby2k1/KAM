"""Check the exact E158 package and its stopped source qualification outcome."""
from hashlib import sha256
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parent
ORIGINAL = {
    "transport": "f3a3756c0881379a96be2a61fcc22ec85f08cf5f194618a8aabe5e9df728921a",
    "resolution": "200e4425f38b9f560fe7b1953b3b7481ee875fc9c986d5b7b582894489a4bb3e",
    "verified-run": "af42a314104b7485fd83336f4e5e1470bd2be2f96ee9268af030196d5145a50d",
    "identity-detail": "5b0d8a7d302dc59537fbdbbbf240f4c3922a06b84d8e510d0000b7f862548ad8",
    "execution-lock": "12a27e07b818597399fa37ff73458e4e92b33659c29386ab11f6b6e93260219e",
    "local-reservation-provenance": "19e26788952cb4f807fafb5d53df1babb909564e41f1a09d1c16f7fe8a8ce92a",
}
ALLOWED = {"README.md", "PROTOCOL.md", "acquire.py", "capture.py", "decide.py", "graph.py",
           "prepare.py", "verify_e158.py", "verify_public.py", "replay_counts.py",
           *(f"receipts/{name}.json" for name in (*ORIGINAL, "parent-metadata", "screen-metadata"))}


def digest(name):
    return sha256((ROOT / name).read_bytes()).hexdigest()


def load(name):
    return json.loads((ROOT / f"receipts/{name}.json").read_bytes())


def main():
    paths = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() or p.is_symlink()}
    assert paths == ALLOWED | {"SHA256SUMS"}
    assert all(not (ROOT / p).is_symlink() for p in paths)
    seen = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        pin, marker, file = line.partition("  ")
        assert marker and file in ALLOWED and file not in seen and pin == digest(file)
        seen.add(file)
        text = (ROOT / file).read_text()
        assert not re.search(r"https?://en\.wikipedia\.org/wiki/[^\s)\"']+", text)
        assert not re.search(r"(?i)[?&](?:oldid|pageids?|revids?)=\d+", text)
    assert seen == ALLOWED
    assert all(digest(f"receipts/{name}.json") == expected for name, expected in ORIGINAL.items())
    assert all(digest(name) == pin for name, pin in load("execution-lock")["code_commitments_sha256"].items())
    p, q, proved = load("transport"), load("resolution"), load("verified-run")
    assert p["transport_status"] == {"ok": 718} and p["timing_seconds"] == 724.742
    assert p["cached_reused_batches"] == 781 and p["official_metadata_transport_complete"]
    assert q["prior_title_identity_counts"] == {"no_mainspace_page": 504, "resolved": 28473}
    assert q["exact_parent_lineage_counts"] == {"author_revision_unavailable": 5,
           "parent_time_not_strictly_earlier": 2, "verified_earlier_same_article_parent": 7701}
    assert q["candidate_title_identity_counts"] == {"no_mainspace_page": 355, "resolved": 2326}
    assert q["current_redirect_title_counts"] == {"resolved": 4}
    assert not q["identity_map_sealed"] and not q["roster_selected"]
    assert q["source_decision"] == "prior_alias_membership_unresolved"
    assert proved["fresh_response_commitments_verified"] == 718
    assert proved["resolution_receipt_sha256"] == ORIGINAL["resolution"]
    assert q["transport_receipt_sha256"] == proved["transport_receipt_sha256"] == ORIGINAL["transport"]
    assert load("identity-detail")["unresolved_reservation_terminal_status_counts"] == {
        "official_missing_title": 503, "page_outside_mainspace": 1,
    }
    print("E158 package verified. Transport completed and reservation identity qualification stopped.")


if __name__ == "__main__":
    main()
