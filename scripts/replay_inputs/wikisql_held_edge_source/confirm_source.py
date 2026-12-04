"""Qualify and seal an independent publisher-test source for WikiSQL blocks 9–16."""

from argparse import ArgumentParser
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import materialize_held as release
import qualify_held as frozen
from qualify import rank
import reserve_held_prefix as prefix


HERE = Path(__file__).resolve().parent
STUDY = "kam-wikisql-publisher-test-band-confirmation-handoff-v1"
NOMINEE = "9-16"
DEVELOPMENT_PIN = "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a"
CONFIRMATION_PROTOCOL_PIN = "8c669c52e9132d3966d2065a4ecddc861835b339d1bcadff83974b38a41247bb"
WORKER_WIRE = release.WORKER_WIRE
WORKER_GEOMETRY = release.WORKER_GEOMETRY
OWNER_ORIENTATION = release.OWNER_ORIENTATION
MANIFEST = release.MANIFEST
QUALIFICATION = "qualification.safe.json"
CASES = frozen.REQUIRED
require = prefix.require


def lineage(protocol_sha256, prefix_manifest_sha256):
    require(protocol_sha256 == CONFIRMATION_PROTOCOL_PIN and release.is_digest(prefix_manifest_sha256),
            "expected the frozen confirmation protocol and independent prefix commitment")
    return {"study": STUDY, "nominee": NOMINEE, "development_receipt_sha256": DEVELOPMENT_PIN,
            "confirmation_protocol_sha256": protocol_sha256, "prefix_manifest_sha256": prefix_manifest_sha256,
            "prior_capacity_sha256": prefix.CAPACITY_PIN}


def read_owner_json(path, pin):
    prefix.owner_path(path, 0o600)
    return prefix.read_pinned(path, pin)


def admit_handoff(root, manifest_sha256, *, protocol_sha256, prefix_manifest_sha256):
    """Verify the source-only confirmation receipt without opening any private rows."""
    expected_lineage = lineage(protocol_sha256, prefix_manifest_sha256)
    prefix.owner_path(root, 0o700, directory=True)
    manifest = read_owner_json(root / MANIFEST, manifest_sha256)
    require(all(manifest.get(key) == value for key, value in expected_lineage.items())
            and manifest.get("cases") == CASES
            and manifest.get("model_executed") is False and manifest.get("worker_contains_answer_orientation") is False,
            "unexpected confirmation handoff lineage")
    pins = manifest["files_sha256"]
    require(set(pins) == {WORKER_WIRE, WORKER_GEOMETRY, OWNER_ORIENTATION}
            and all(release.is_digest(pin) for pin in pins.values()), "unexpected confirmation sheet commitments")
    receipt = read_owner_json(root / QUALIFICATION, manifest["source_qualification_sha256"])
    require(all(receipt.get(key) == value for key, value in expected_lineage.items())
            and receipt.get("status") == "source-capacity-pass"
            and receipt.get("qualified_independent_components") == receipt.get("required_independent_components") == CASES
            and receipt.get("prior_prefix_excluded_components") == prefix.PREFIX_COUNT
            and receipt.get("selected_reserved_family_overlap") == 0
            and receipt.get("model_evaluated") is False and receipt.get("source_only") is True,
            "the confirmation source qualification did not pass")
    return manifest


def legacy_sheet(sheet):
    """Reuse the original row checks after authenticating the new top-level study."""
    require(sheet.get("study") == STUDY and set(sheet) == {"study", "rows"}, "unexpected confirmation sheet schema")
    return sheet | {"study": release.STUDY}


def load_worker(root, manifest_sha256, *, protocol_sha256, prefix_manifest_sha256):
    """Authenticate and return only the blind inputs, with the original worker ABI."""
    manifest = admit_handoff(root, manifest_sha256, protocol_sha256=protocol_sha256,
                             prefix_manifest_sha256=prefix_manifest_sha256)
    worker = root / "worker"
    prefix.owner_path(worker, 0o700, directory=True)
    sheets = [legacy_sheet(read_owner_json(worker / name, manifest["files_sha256"][name]))
              for name in (WORKER_WIRE, WORKER_GEOMETRY)]
    return release.worker_cases(*sheets, expected=CASES)


def load_owner(root, manifest_sha256, case_ids, *, protocol_sha256, prefix_manifest_sha256):
    """Return answer orientation only after the owner has authenticated blind tapes."""
    manifest = admit_handoff(root, manifest_sha256, protocol_sha256=protocol_sha256,
                             prefix_manifest_sha256=prefix_manifest_sha256)
    owner = root / "owner"
    prefix.owner_path(owner, 0o700, directory=True)
    sheet = legacy_sheet(read_owner_json(owner / OWNER_ORIENTATION, manifest["files_sha256"][OWNER_ORIENTATION]))
    require(len(case_ids) == len(set(case_ids)) == CASES, "confirmation case roster changed")
    release.validate_orientation(sheet, case_ids)
    return sheet["rows"]


def approved_prefix(args):
    require(prefix.admit_nominee(args.development_receipt, DEVELOPMENT_PIN) == NOMINEE,
            "the frozen development nominee changed")
    frozen.require_pin(args.confirmation_protocol, args.confirmation_protocol_sha256)
    reservation_root = args.prefix_bundle
    prefix.owner_path(reservation_root, 0o700, directory=True)
    summary = read_owner_json(reservation_root / prefix.MANIFEST, args.prefix_manifest_sha256)
    require(summary.get("development_nominee") == NOMINEE and summary.get("development_receipt_sha256") == DEVELOPMENT_PIN
            and summary.get("new_held_panel_drawn") is False, "old reservation is not the authorized nominee’s receipt")
    return prefix.load_reserved_members(reservation_root, args.prefix_manifest_sha256)


def remove_reserved(families, reserved):
    """Exclude complete transitive families after rebuilding the original identity graph."""
    def family_order(root):
        return frozen.ordering("family", root)

    rows = prefix.original_prefix(families, family_order, pool_count=prefix.ORIGINAL_POOL,
                                  prefix_count=prefix.PREFIX_COUNT)
    require(prefix.reserved_members(rows, family_order, prefix.PREFIX_COUNT) == reserved,
            "owner reservation does not equal the reconstructed original inspected prefix")
    remaining = {root: members for root, members in families.items() if reserved.isdisjoint(members)}
    require(len(families) - len(remaining) == prefix.PREFIX_COUNT,
            "unexpected complete-family exclusion count")
    return remaining


def owner_keys(master, past_key_sha256):
    fingerprint = sha256(master).hexdigest()
    require(len(master) == 32 and fingerprint != past_key_sha256,
            "a fresh independent 32-byte owner key is required")
    # Keep source order and worker handles independently domain-separated.
    order, handles = (hmac.digest(master, frozen.w.canonical((STUDY, label)), "sha256")
                      for label in ("source-order", "opaque-handles"))
    return order, handles, fingerprint


def qualify_source(args, capacity, reserved, tokenizer, order_key):
    lock = frozen.load_e641()
    frozen.require_pin(frozen.FALLBACK / "qualification.safe.json", capacity["prior_source_receipt_sha256"])
    require(lock["publisher_revision"] == capacity["publisher_revision"]
            and lock["archive_sha256"] == capacity["publisher_archive_sha256"], "publisher archive lineage changed")
    expected_named = capacity["reservation_receipt"]["source_sha256"]["named earlier question/document reservation artifacts"]
    require(sorted({frozen.file_sha(path) for path in args.reserve}) == expected_named,
            "named historical reservation inputs changed")
    inventory, historical = frozen.load_prior(args, frozen.file_sha)
    require(historical == capacity["reservation_receipt"], "historical reservations changed")
    prefix.owner_path(args.archive, 0o600)
    with TemporaryDirectory(prefix="kam-wikisql-band-confirmation-source-") as temporary:
        root = Path(temporary)
        transport = frozen.source_members(args.archive, root, lock)
        tables, questions, original, population, matches = frozen.identities(root, lock, inventory)
        require(transport == capacity["transport"] and population == capacity["population"]
                and matches == capacity["prior_component_match_reasons"], "original source closure or transport changed")
        remaining = remove_reserved(original, reserved)
        accepted, profiles, attrition = release.accepted_candidates(root, tables, questions, remaining, tokenizer, order_key)
    by_family = {rank("family", component): frozenset(members) for component, members in remaining.items()}
    require(len(by_family) == len(remaining), "confirmation family handles are ambiguous")
    selected_families = [key["family"] for _, key, _ in accepted]
    require(len(selected_families) == len(set(selected_families)) == len(profiles) <= CASES
            and all(family in by_family and reserved.isdisjoint(by_family[family])
                    and ("test", key["table_id"]) in by_family[family]
                    for family, (_, key, _) in zip(selected_families, accepted, strict=True)),
            "selected case is outside the remaining transitive family roster")
    summary = {"old_pool_components": len(original), "remaining_test_identity_components": len(remaining),
               "remaining_test_tables": sum(map(len, remaining.values())), "population": population,
               "prior_prefix_excluded_components": len(original) - len(remaining),
               "selected_reserved_family_overlap": 0, "selected_search_counts": attrition,
               "transport": transport, "prior_component_match_reasons": matches}
    return accepted, summary


def release_confirmation(out, sheets, receipt, *, protocol_sha256, prefix_manifest_sha256):
    """Atomically release blind and owner sheets after checking the exact 48-case handoff."""
    with TemporaryDirectory(prefix=".kam-confirmation-", dir=out) as temporary:
        root = Path(temporary)
        (root / "worker").mkdir(mode=0o700)
        (root / "owner").mkdir(mode=0o700)
        wire, geometry, orientation = (sheet | {"study": STUDY} for sheet in sheets)
        pins = {WORKER_WIRE: frozen.write(root / "worker" / WORKER_WIRE, wire),
                WORKER_GEOMETRY: frozen.write(root / "worker" / WORKER_GEOMETRY, geometry),
                OWNER_ORIENTATION: frozen.write(root / "owner" / OWNER_ORIENTATION, orientation)}
        qualification_pin = frozen.write(root / QUALIFICATION, receipt)
        manifest = lineage(protocol_sha256, prefix_manifest_sha256) | {
            "source_qualification_sha256": qualification_pin, "files_sha256": pins, "cases": CASES,
            "model_executed": False, "worker_contains_answer_orientation": False,
        }
        manifest_pin = frozen.write(root / MANIFEST, manifest)
        cases = load_worker(root, manifest_pin, protocol_sha256=protocol_sha256, prefix_manifest_sha256=prefix_manifest_sha256)
        load_owner(root, manifest_pin, [case["id"] for case in cases], protocol_sha256=protocol_sha256,
                   prefix_manifest_sha256=prefix_manifest_sha256)
        root.rename(out / "handoff")
    return manifest_pin, qualification_pin


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("archive", "out", "tokenizer", "development-receipt", "confirmation-protocol", "prefix-bundle",
                 "new-owner-key", "reserve-wtq", "reserve-tabfact", "reserve-oracle-parent",
                 "reserve-twowiki-dev", "reserve-twowiki-train"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("confirmation-protocol-sha256", "prefix-manifest-sha256"):
        parser.add_argument("--" + name, required=True)
    for name in ("reserve-tabver", "reserve"):
        parser.add_argument("--" + name, required=True, type=Path, action="append")
    args = parser.parse_args()
    os.umask(0o077)
    scope = lineage(args.confirmation_protocol_sha256, args.prefix_manifest_sha256)
    prefix.owner_path(args.out, 0o700, directory=True)
    require(not any(args.out.iterdir()), "an empty owner output directory is required")
    capacity = release.admit_capacity(HERE / "capacity.safe.json")
    prefix.check_counts(capacity)
    reserved = approved_prefix(args)
    prefix.owner_path(args.new_owner_key, 0o600)
    order, handles, master_pin = owner_keys(args.new_owner_key.read_bytes(), capacity["owner_order_key_sha256"])
    frozen.require_pin(args.tokenizer, capacity["tokenizer_sha256"])
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    require(tokenizer.token_to_id("<|begin_of_text|>") == 128000, "frozen tokenizer BOS changed")
    accepted, diagnostics = qualify_source(args, capacity, reserved, tokenizer, order)
    receipt = scope | diagnostics | {
        "status": "source-capacity-pass" if len(accepted) == CASES else "source-capacity-miss",
        "qualified_independent_components": len(accepted), "required_independent_components": CASES,
        "model_evaluated": False, "source_only": True, "owner_key_sha256": master_pin,
        "source_qualifier_sha256": frozen.file_sha(Path(__file__)), "tokenizer_sha256": capacity["tokenizer_sha256"],
        "publisher_archive_sha256": capacity["publisher_archive_sha256"], "publisher_revision": capacity["publisher_revision"],
    }
    if len(accepted) != CASES:
        pin = frozen.write(args.out / QUALIFICATION, receipt)
        print(json.dumps({"status": receipt["status"], "source_qualification_sha256": pin}, sort_keys=True))
        return 2
    sheets = release.render_candidates(accepted, tokenizer, handles)
    manifest_pin, qualification_pin = release_confirmation(
        args.out, sheets, receipt, protocol_sha256=args.confirmation_protocol_sha256,
        prefix_manifest_sha256=args.prefix_manifest_sha256)
    print(json.dumps({"status": receipt["status"], "cases": CASES, "handoff_sha256": manifest_pin,
                      "source_qualification_sha256": qualification_pin}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
