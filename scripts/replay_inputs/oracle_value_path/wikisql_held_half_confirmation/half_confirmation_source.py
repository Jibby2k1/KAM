"""Qualify, seal and admit the third independent WikiSQL direct-read cohort."""

from argparse import ArgumentParser
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wikisql_three_fact_source"))

import frozen_population as population  # noqa: E402
from qualify import rank  # noqa: E402
from reserve_triad_pool import (  # noqa: E402
    FIRST_CAPACITY_SHA256, FIRST_PREFIX_MANIFEST_SHA256, SECOND_CAPACITY_SHA256,
    half_trial_families, write_reservation,
)

frozen, release, prefix = population.frozen, population.release, population.prefix
require = prefix.require
STUDY = "kam-wikisql-publisher-test-half-confirmation-handoff-v1"
NOMINEE, PARENT = "9-12", "9-16"
DEVELOPMENT_PIN = "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a"
PROSPECT_PIN = "92a04c2d8bb2bce3615be4f475785d9250a9320e085df6354e6f26684d26dd0e"
HALF_DEVELOPMENT_PIN = "672a59d6af94e4d9873ca368ac7fd8a59c7a7ed4844a7de78fa7520dc9bc88f5"
HELD_PARENT_PIN = "2a03ba8b62edc0c967edd1e4e545ba52253b4fab5303b87265acbd5e7ff50fef"
CONFIRMATION_PROTOCOL_PIN = "b544ee0dd5db0ff87fba6ddb0aef952dd6eaf94876e59ba9850cd07183abceef"
WORKER_WIRE, WORKER_GEOMETRY = release.WORKER_WIRE, release.WORKER_GEOMETRY
OWNER_ORIENTATION, MANIFEST = release.OWNER_ORIENTATION, release.MANIFEST
QUALIFICATION = "qualification.safe.json"
CASES = frozen.REQUIRED
SEEDS = (731201, 731211, 731221)


def lineage(protocol_sha256, prefix_manifest_sha256):
    require(protocol_sha256 == CONFIRMATION_PROTOCOL_PIN and prefix_manifest_sha256 == FIRST_PREFIX_MANIFEST_SHA256,
            "expected the frozen half confirmation prospect and original prefix commitment")
    return {
        "study": STUDY, "nominee": NOMINEE, "parent_band": PARENT,
        "development_receipt_sha256": DEVELOPMENT_PIN, "half_development_receipt_sha256": HALF_DEVELOPMENT_PIN,
        "held_parent_confirmation_sha256": HELD_PARENT_PIN, "prospect_sha256": PROSPECT_PIN,
        "confirmation_protocol_sha256": protocol_sha256, "prefix_manifest_sha256": prefix_manifest_sha256,
        "prior_capacity_sha256": FIRST_CAPACITY_SHA256, "second_capacity_sha256": SECOND_CAPACITY_SHA256,
    }


def read_owner(path, pin):
    prefix.owner_path(path, 0o600)
    return prefix.read_pinned(path, pin)


def admit_handoff(root, manifest_sha256, *, protocol_sha256, prefix_manifest_sha256):
    scope = lineage(protocol_sha256, prefix_manifest_sha256)
    prefix.owner_path(root, 0o700, directory=True)
    manifest = read_owner(root / MANIFEST, manifest_sha256)
    require(all(manifest.get(key) == value for key, value in scope.items()) and manifest.get("cases") == CASES
            and manifest.get("model_executed") is False and manifest.get("worker_contains_answer_orientation") is False
            and release.is_digest(manifest["pool_partition_sha256"]), "unexpected third-cohort handoff lineage")
    sheets = manifest["files_sha256"]
    require(set(sheets) == {WORKER_WIRE, WORKER_GEOMETRY, OWNER_ORIENTATION}
            and all(release.is_digest(pin) for pin in sheets.values()), "unexpected half-confirmation sheet commitments")
    capacity = read_owner(root / QUALIFICATION, manifest["source_qualification_sha256"])
    require(all(capacity.get(key) == value for key, value in scope.items())
            and capacity["pool_partition_sha256"] == manifest["pool_partition_sha256"]
            and capacity["qualified_independent_components"] == capacity["required_independent_components"] == CASES
            and capacity["selected_reserved_family_overlap"] == 0
            and capacity["historic_inspected_prefix_components"] == [123, 109]
            and capacity["separate_triad_reserved_components"] == 384
            and capacity["status"] == "source-capacity-pass" and capacity["source_only"] is True
            and capacity["model_evaluated"] is False, "third-cohort source authority did not pass")
    return manifest


def legacy_sheet(sheet):
    require(set(sheet) == {"study", "rows"} and sheet["study"] == STUDY, "unexpected half-confirmation sheet schema")
    return sheet | {"study": release.STUDY}


def load_worker(root, manifest_sha256, *, protocol_sha256, prefix_manifest_sha256):
    manifest = admit_handoff(root, manifest_sha256, protocol_sha256=protocol_sha256,
                             prefix_manifest_sha256=prefix_manifest_sha256)
    directory = root / "worker"
    prefix.owner_path(directory, 0o700, directory=True)
    sheets = [legacy_sheet(read_owner(directory / name, manifest["files_sha256"][name]))
              for name in (WORKER_WIRE, WORKER_GEOMETRY)]
    return release.worker_cases(*sheets, expected=CASES)


def load_owner(root, manifest_sha256, case_ids, *, protocol_sha256, prefix_manifest_sha256):
    manifest = admit_handoff(root, manifest_sha256, protocol_sha256=protocol_sha256,
                             prefix_manifest_sha256=prefix_manifest_sha256)
    directory = root / "owner"
    prefix.owner_path(directory, 0o700, directory=True)
    sheet = legacy_sheet(read_owner(directory / OWNER_ORIENTATION, manifest["files_sha256"][OWNER_ORIENTATION]))
    require(len(case_ids) == len(set(case_ids)) == CASES, "the half-confirmation case roster changed")
    release.validate_orientation(sheet, case_ids)
    return sheet["rows"]


def authorize(args):
    frozen.require_pin(args.confirmation_protocol, CONFIRMATION_PROTOCOL_PIN)
    require(prefix.admit_nominee(args.development_receipt, DEVELOPMENT_PIN) == PARENT,
            "original full-band development nomination changed")
    half = prefix.read_pinned(args.half_development_receipt, HALF_DEVELOPMENT_PIN)
    parent = prefix.read_pinned(args.held_parent_confirmation, HELD_PARENT_PIN)
    require(half["decision"] == "one_half_nominated" and half["nominee"] == NOMINEE
            and half["eligible_halves"] == [NOMINEE] and half["halves"][NOMINEE]["gate"]["passed"] is True
            and half["fidelity"]["held_worlds_used_in_selection"] is False and tuple(half["fixed_seeds"]) == SEEDS
            and half["development_nomination_sha256"] == DEVELOPMENT_PIN and half["held_confirmation_sha256"] == HELD_PARENT_PIN
            and half["protocol_sha256"] == PROSPECT_PIN and parent["decision"] == "held_band_pass"
            and parent["nominee"] == PARENT and parent["development_nomination_sha256"] == DEVELOPMENT_PIN,
            "the selected half lacks its frozen passing screen and independent parent-band evidence")
    return lineage(args.confirmation_protocol_sha256, args.prefix_manifest_sha256)


def owner_keys(path, forbidden):
    prefix.owner_path(path, 0o600)
    master = path.read_bytes()
    pin = sha256(master).hexdigest()
    require(len(master) == 32 and pin not in forbidden, "the third cohort requires a fresh independent owner key")
    order, handles = (hmac.digest(master, frozen.w.canonical((STUDY, label)), "sha256")
                      for label in ("source-order", "opaque-handles"))
    return order, handles, pin


def release_cohort(out, sheets, receipt, scope, pool_pin):
    with TemporaryDirectory(prefix=".kam-half-confirmation-", dir=out) as temporary:
        root = Path(temporary)
        (root / "worker").mkdir(mode=0o700)
        (root / "owner").mkdir(mode=0o700)
        wire, geometry, owner = (sheet | {"study": STUDY} for sheet in sheets)
        files = {
            WORKER_WIRE: frozen.write(root / "worker" / WORKER_WIRE, wire),
            WORKER_GEOMETRY: frozen.write(root / "worker" / WORKER_GEOMETRY, geometry),
            OWNER_ORIENTATION: frozen.write(root / "owner" / OWNER_ORIENTATION, owner),
        }
        capacity_pin = frozen.write(root / QUALIFICATION, receipt)
        manifest = scope | {"cases": CASES, "source_qualification_sha256": capacity_pin, "files_sha256": files,
                            "pool_partition_sha256": pool_pin, "model_executed": False,
                            "worker_contains_answer_orientation": False}
        pin = frozen.write(root / MANIFEST, manifest)
        check = {"protocol_sha256": scope["confirmation_protocol_sha256"],
                 "prefix_manifest_sha256": scope["prefix_manifest_sha256"]}
        cases = load_worker(root, pin, **check)
        load_owner(root, pin, [case["id"] for case in cases], **check)
        root.rename(out / "handoff")
    return pin, capacity_pin


def qualify(args):
    os.umask(0o077)
    scope = authorize(args)
    prefix.owner_path(args.out, 0o700, directory=True)
    require(not any(args.out.iterdir()), "the third cohort requires a fresh owner destination")
    with population.verified_population(args) as (folder, tables, questions, groups, first, second):
        order, handles, owner_pin = owner_keys(args.new_owner_key, {first["owner_order_key_sha256"], second["owner_key_sha256"]})
        frozen.require_pin(args.tokenizer, first["tokenizer_sha256"])
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        require(tokenizer.token_to_id("<|begin_of_text|>") == 128000, "the pinned tokenizer BOS changed")
        partition = args.out / "partition"
        partition.mkdir(mode=0o700)
        _, pool_pin, pool = write_reservation(partition, groups)
        candidates = half_trial_families(groups)
        accepted, profiles, attrition = release.accepted_candidates(folder, tables, questions, candidates, tokenizer, order)
        memberships = {rank("family", component): frozenset(members) for component, members in candidates.items()}
        selected = [key["family"] for _, key, _ in accepted]
        require(len(selected) == len(set(selected)) == len(profiles) <= CASES
                and len(memberships) == len(candidates)
                and all(family in memberships and ("test", key["table_id"]) in memberships[family]
                        for family, (_, key, _) in zip(selected, accepted, strict=True)),
                "the selected case lies outside the frozen independent half pool")
        eligible = len(accepted) == CASES
        receipt = scope | {
            "status": "source-capacity-pass" if eligible else "source-capacity-miss",
            "qualified_independent_components": len(accepted), "required_independent_components": CASES,
            "pool_partition_sha256": pool_pin, "half_pool_components": len(candidates),
            "historic_inspected_prefix_components": [123, 109], "separate_triad_reserved_components": pool["root_counts"]["triad_pool"],
            "selected_reserved_family_overlap": 0, "selected_search_counts": attrition, "source_only": True,
            "model_evaluated": False, "owner_key_sha256": owner_pin, "source_qualifier_sha256": frozen.file_sha(Path(__file__)),
            "tokenizer_sha256": first["tokenizer_sha256"], "publisher_archive_sha256": first["publisher_archive_sha256"],
            "publisher_revision": first["publisher_revision"],
        }
        if not eligible:
            pin = frozen.write(args.out / QUALIFICATION, receipt)
            return {"status": receipt["status"], "source_qualification_sha256": pin}, 2
        sheets = release.render_candidates(accepted, tokenizer, handles)
        handoff_pin, capacity_pin = release_cohort(args.out, sheets, receipt, scope, pool_pin)
    return {"status": receipt["status"], "cases": CASES, "handoff_sha256": handoff_pin,
            "source_qualification_sha256": capacity_pin, "pool_partition_sha256": pool_pin}, 0


def main():
    parser = ArgumentParser(description=__doc__)
    population.add_population_args(parser)
    for name in ("out", "tokenizer", "development-receipt", "half-development-receipt", "held-parent-confirmation",
                 "confirmation-protocol", "new-owner-key"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--confirmation-protocol-sha256", required=True)
    result, status = qualify(parser.parse_args())
    print(json.dumps(result, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
