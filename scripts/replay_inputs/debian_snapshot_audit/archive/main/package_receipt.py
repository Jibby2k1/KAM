"""Package only signed metadata pins and aggregate source-qualification counts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from fetch_release import PLAN, PLAN_PATH, PLAN_SHA256, ROOT, WORK


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("output", type=Path)
    config = args.parse_args()
    ledger_path = ROOT / "bounded-fetch-ledger.json"
    signed_path = WORK / "signed-budget.json"
    signatures_path = WORK / "signature-pins.json"
    early_path = ROOT / "early-qualification.json"
    full_path = ROOT / "main-qualification.json"
    witness_path = ROOT / "group-unique-witness.json"
    stages = [json.loads(path.read_bytes()) for path in (
        ledger_path, signed_path, signatures_path, early_path, full_path, witness_path,
    )]
    ledger, signed, signatures, early, full, witness = stages
    assert digest(PLAN_PATH) == early["plan_sha256"] == full["plan_sha256"] == PLAN_SHA256
    assert full["signed_budget_sha256"] == early["signed_budget_sha256"] == digest(signed_path)
    assert signed["signature_receipt_sha256"] == digest(signatures_path)
    assert early["early_stop_passed"] and signatures["negative_control_tampered_cleartext_rejected"]
    assert witness["registered_qualification_sha256"] == digest(full_path)
    assert witness["witness_script_sha256"] == digest(ROOT / "group_unique_witness.py")
    assert witness["source_groups_unique_across_all_roles_and_phases"]
    assert ledger["verified"].keys() == signed["indexes_by_sha256"].keys()
    assert len(ledger["attempts"]) == len(ledger["verified"])
    assert all(row["ok"] for row in ledger["attempts"])
    observed_bytes = sum(row["reserved_bytes"] for row in ledger["attempts"])
    assert observed_bytes == ledger["reserved_transfer_bytes"] == signed["unique_compressed_bytes"]
    assert observed_bytes == full["compressed_bytes_verified"] <= signed["compressed_budget_bytes"]
    assert full["requested_effective_capture_pairs"] == 23
    assert full["ledger_sha256"] == digest(ledger_path)
    assert full["code_sha256"] == digest(ROOT / "audit_main.py")
    assert early["code_sha256"] == digest(ROOT / "audit_main_early.py")
    assert all(
        row.get("independent_same_visible_input_oracle_views", 0) == 5 * row.get("matched_sham_target_addresses", 0)
        for row in full["cohorts"].values()
    )
    programs = (
        "fetch_release.py", "verify_signatures.mjs", "pin_budget.py", "fetch_indexes.py",
        "project_pending.py", "audit_main_early.py", "audit_main.py", "group_unique_witness.py",
    )
    result = {
        "protocol": "kam-ld06-debian-main-source-expansion-public-receipt-v1",
        "scope": (
            "Source qualification only, with independently checked exact archive interpretations. "
            "The study endpoint precedes any model fitting or scored model holdout."
        ),
        "plan": PLAN,
        "public_sources": {
            "archive": "https://snapshot.debian.org/",
            "timestamp_api": "https://salsa.debian.org/snapshot-team/snapshot/-/blob/fec4bfc7a1d1ecbef411dca8677b6eb6f179d08b/API",
            "package_fields": "https://www.debian.org/doc/debian-policy/ch-controlfields.html",
            "published_signing_keys": "https://ftp-master.debian.org/keys.html",
            "authentication_chain": "https://www.debian.org/doc/manuals/debian-handbook/sect.package-authentication.en.html",
        },
        "authentication_and_acquisition": {
            **{key: signed[key] for key in (
                "authenticated_release_envelopes", "declared_indexes", "unique_sha256_indexes",
                "unique_compressed_bytes", "compressed_budget_bytes", "budget_passed", "early_eval_chunk_unique_bytes",
            )},
            "archive_signing_key_pins": signatures["keys"],
            "modified_release_cleartext_rejected": True,
            "reserved_and_verified_compressed_bytes": observed_bytes,
            "failed_metadata_index_attempts": 0,
            "capture_import_and_signed_release_pins": signed["releases"],
        },
        "early_qualification": early,
        "complete_source_qualification": full,
        "group_unique_witness_sensitivity": witness,
        "qualification_interpretation": (
            "The pilot estimates source capacity under exact metadata grouping and weekly sampled archive clocks. "
            "The stable codename control is required; the index scope uses amd64 only. "
            "Unique typed addresses within a source group still share group and time dependencies."
        ),
        "exact_oracle_scope": (
            "Independent stanza and raw version extraction agree before source joining. Independent projected "
            "state and SQL replay agree on previous, real update, sham, no-op and withholding, with equal visible "
            "query and 32-record stable tail. Matching cardinality is checked from grouped neighbor deficiency."
        ),
        "immutable_evidence_sha256": {
            path.name: digest(path) for path in (ledger_path, signed_path, signatures_path, early_path, full_path, witness_path)
        },
        "verification_programs_sha256": {name: digest(ROOT / name) for name in programs},
    }
    config.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(digest(config.output), config.output)


if __name__ == "__main__":
    main()
