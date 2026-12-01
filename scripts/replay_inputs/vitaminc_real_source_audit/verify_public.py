"""Verify the E146 public package and reconcile its fixed count-only receipts."""
from hashlib import sha256
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parent
FILES = {
    "FOLLOW_UP.md", "FORMATTER-INTERPRETATION.md", "PAGE-READBACK.md", "PROTOCOL.md", "README.md",
    "RESERVATION-CHECK.md", "inspect_release.py", "qualify.py", "replay_offline.py", "source-lock.json",
    "verify_cases.py", "verify_mediawiki.py", "verify_page_readback.py", "verify_public.py",
    "verify_reservations.py",
    *("receipts/" + name + ".json" for name in (
        "capacity", "combined-dev-schema", "flagging-schema", "mediawiki-spotcheck",
        "official-page-readback", "official-page-reservations", "real-schema",
        "selected-case-readback",
    )),
}
ORIGINAL_RECEIPTS = {
    "capacity": "62816dac202369c7d85631ebbc6b9f318e33d408ad09505615ec7e51ddc14a34",
    "combined-dev-schema": "9f92bd9b48c999371e2b350742f281a0a8cdd860d33154c15038a4a6b4bf302f",
    "flagging-schema": "cd9e96547fc088deeb538dc674fd02a8a0a2c2efb10db2d1d15935f895324260",
    "mediawiki-spotcheck": "626140bbdda13218b57fef23c54ded1860c15523916059d4fa36f02bbf4a4760",
    "official-page-readback": "ef64abcabb017eb65c02121ec9c9d4838359239e0efd160cbbdc8912a817c2cd",
    "official-page-reservations": "a247ca586a04dc2e176fe216921a06b994577f80a480df2018fbd10b54a385b0",
    "real-schema": "69b2878847e096c345bd4920c7b90460b8b25ccdf2fda7adcc7f0ad422a4552b",
    "selected-case-readback": "c6b843677c417c326c235236710df8025e37f85d70ea3df2b58e173b08664cd7",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(name):
    return sha256((ROOT / name).read_bytes()).hexdigest()


def load(name):
    return json.loads((ROOT / name).read_bytes())


def receipt(name):
    return load(f"receipts/{name}.json")


def check_package_tree():
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() or p.is_symlink()}
    require(actual == FILES | {"SHA256SUMS"}, "unexpected public package files")
    require(all(not (ROOT / name).is_symlink() for name in actual), "public package contains a symlink")
    manifest = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, separator, name = line.partition("  ")
        require(separator and name in FILES and name not in manifest, "invalid manifest path")
        require(bool(re.fullmatch("[0-9a-f]{64}", expected)), "invalid manifest SHA-256")
        manifest[name] = expected
    require(set(manifest) == FILES, "incomplete manifest")
    for name, expected in manifest.items():
        require(digest(name) == expected, "public file digest mismatch")
        body = (ROOT / name).read_text()
        # The one source-shaped URL is an unchanged generated title fixture.
        if name == "qualify.py":
            fixture_url = "https://en.wikipedia.org/" + "wiki/A_b"
            body = body.replace(fixture_url, "")
        require(not re.search(r"(?i)https?://[^/\s]*(?:wikipedia\.org/wiki/|wikipedia\.org/.+?[?&]oldid=)",
                              body), "article-instance URL in package")
        require(not re.search(r"(?i)[?&](?:pageid|revids?|oldid|titles)=\d", body), "literal public row key in URL")
    for name, expected in ORIGINAL_RECEIPTS.items():
        require(digest(f"receipts/{name}.json") == expected, "historical aggregate digest mismatch")


def check_offline_counts(capacity):
    phase_schema = capacity["phase_schema"]
    source_lock = load("source-lock.json")
    require(source_lock["sealed_before_row_read"], "prespecification marker missing")
    require(source_lock["protocol_sha256"] == digest("PROTOCOL.md"), "protocol lock mismatch")
    for name, expected in capacity["commitments"].items():
        require(name in FILES and digest(name) == expected, "capacity code or source lock mismatch")
    require(set(capacity["official_archive_members_read"]) == {
        "vitaminc/dev.jsonl", "vitaminc_real/test.jsonl",
        "vitaminc_flagging/dev.jsonl", "vitaminc_flagging/test.jsonl",
    }, "wrong publisher partition membership")
    native_test = phase_schema["test"]["counts"]
    native_dev = phase_schema["dev"]["counts"]
    require(native_test["official_rows"] == native_test["native_rows"] == 34481, "wrong test row count")
    require(native_dev["official_synthetic_rows_excluded"] == 20764
            and native_dev["native_rows"] == 42290
            and native_dev["official_rows"] == 63054, "wrong development partition counts")
    for phase, count in phase_schema.items():
        require(sum(count["native_labels"].values()) == count["counts"]["native_rows"], "wrong label total")
    require((native_test["two_sided_exact_nfc_space"], native_dev["two_sided_exact_nfc_space"]) == (403, 229)
            and (native_test["two_sided_exact_tokens"], native_dev["two_sided_exact_tokens"]) == (8064, 10075),
            "wrong two-sided witness totals")
    require(native_test["unique_witness_key"] == 9874 and native_dev["unique_witness_key"] == 11974,
            "wrong exact witness key totals")
    strict = capacity["capacity_exact_nfc_and_whitespace"]
    tokens = capacity["capacity_exact_tokens"]
    require(not strict["source_gate_passed"] and tokens["source_gate_passed"], "wrong component capacity decision")
    require(tuple(strict["phase"][p]["unreserved_capacity_components"] for p in ("test", "dev")) == (83, 83),
            "wrong strict component scope")
    require(tuple(tokens["phase"][p]["unreserved_capacity_components"] for p in ("test", "dev")) == (1263, 1271),
            "wrong exact token component scope")
    require(capacity["reservation_and_article_components"]["total_reserved_components"] == 135
            and tokens["cross_phase_components_reserved_for_test"] == 3, "wrong archived reservation counts")
    selected = receipt("selected-case-readback")
    require(selected["source_capacity_sha256"] == ORIGINAL_RECEIPTS["capacity"], "readback points to wrong roster")
    for phase, n, split in (("test", 512, (274, 238)), ("dev", 64, (28, 36))):
        case_stats = selected["by_phase"][phase]
        roster = tokens["phase"][phase]
        require(n == roster["selected_components"] == case_stats["unchanged_claim_pairs"]
                == case_stats["independently_confirmed_ordered_author_witnesses"]
                and case_stats["native_publisher_evidence_rows"] == 2 * n, "wrong independent case counts")
        require(tuple(roster["selected_directions"][d] for d in ("support_earlier", "support_later")) == split,
                "wrong chronological counts")


def check_public_page_counts():
    spot = receipt("mediawiki-spotcheck")
    page = receipt("official-page-reservations")
    repeat = receipt("official-page-readback")
    for ref in (spot["source_capacity_sha256"], page["commitments"]["capacity_sha256"], repeat["capacity_sha256"]):
        require(ref == ORIGINAL_RECEIPTS["capacity"], "public page check points to wrong roster")
    for phase in ("test", "dev"):
        sample = spot["by_phase"][phase]
        require(sample["sampled_components"] == sample["public_revision_resolved"]
                == sample["public_parent_resolved"] == sample["parent_same_article_strictly_earlier"] == 6,
                "wrong public parent sample counts")
    require(page["commitments"]["plan_sha256"] == digest("RESERVATION-CHECK.md")
            and page["commitments"]["audit_script_sha256"] == digest("verify_reservations.py"),
            "historical page audit provenance mismatch")
    require(repeat["script_sha256"] == digest("verify_page_readback.py")
            and repeat["readback_plan_sha256"] == digest("PAGE-READBACK.md"), "retry provenance mismatch")
    test, dev = (page["by_phase"][p] for p in ("test", "dev"))
    require(test["public_distinct_resolved_pages"] == 450 and dev["public_distinct_resolved_pages"] == 50
            and test["public_revision_unresolved"] == 62 and dev["public_revision_unresolved"] == 14,
            "wrong initial public page resolution")
    require(test["current_title_matches_existing_reservation"] == 4
            and dev["current_title_matches_existing_reservation"] == 1, "wrong initial reservation intersections")
    require(page["cross_phase_public_page_id_collisions"] == repeat["cross_phase_public_page_id_collisions"] == 0,
            "wrong observed cross-phase page collisions")
    require(sum(v["resolved_revision"] for v in repeat["counts"].values()) == 300
            and sum(v["reserved_current_title"] for v in repeat["counts"].values()) == 3,
            "wrong bounded retry counts")
    require(repeat["transport_error_counts"] == {"redirect": {"HTTPError": 4}, "revision": {"HTTPError": 20}}
            and repeat["full_page_and_reservation_gate_passed"] is False, "wrong retry transport or decision status")


def main():
    check_package_tree()
    check_offline_counts(receipt("capacity"))
    check_public_page_counts()
    print("E146 verified. Original source evidence, count-only receipts and failed page gate reconcile.")


if __name__ == "__main__":
    main()
