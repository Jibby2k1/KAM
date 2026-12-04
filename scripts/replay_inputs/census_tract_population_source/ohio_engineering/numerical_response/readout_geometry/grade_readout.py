"""Authenticate original and new Ohio tapes before opening owner orientation."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace

import issue_ohio_engineering
import grade_numerical_formats as archive
import grade_ohio_stock as prior
import numerical_formats as fmt
import reduce_numerical_formats as earlier

from readout_binding import (
    DIGEST, JOB, OLD_GRADE, OLD_ISSUANCE, OLD_JOB, OLD_PROTOCOL, OLD_ROLE_STAGE, OLD_WORKER_RECEIPT,
    OLD_WORKER_STAGE, OLD_WORKER_TAPE, SAFE_NAME, TAPE_NAME, TAPE_STUDY, VIEWS, WORKER_STUDY,
    load_response, metadata, old_grade, require, validate_stage,
)
from reduce_readout import summarize, verify_replay


EXPECTED_DEPENDENCIES = (
    (archive, "a1f186ddc38e2d949f78218330a118ea7914daffee0a5063822316056539a5f8"),
    (prior, "a6cd534fbaa74cc7871fd48768e3021790eb429a7bac46ac0c2c281f3718a4b2"),
    (fmt, "b3f97daefbbc96c7e59d776f3b726f068cd9955142e75713856bbf05f00a270c"),
    (earlier, "d7399902bc6cee88335b5dbdb1ebdb836f08882435587bc9ffb067391fac8743"),
    (archive.worker, "8698005fc9f524b87f30207105240c83b16c66bd806545d00f7d3c1b217ff4f0"),
    (issue_ohio_engineering, "fc3d38a7256c0d3d6ac3f6d354be115bb7958a5b7a5ec813a42a375a28bf9261"),
)


def authenticate_new(args, stock, native, wire_pin, rows):
    prior.owner_directory(args.worker_dir)
    widths = [len(row[fmt.ABC]) for row in rows]
    expected = metadata(SimpleNamespace(**vars(args), issuance_sha256=OLD_ISSUANCE, wire_sha256=wire_pin),
                        stock, native, args.worker_job, [min(widths), max(widths)])
    safe = prior.signed_json(args.worker_dir / SAFE_NAME, args.worker_receipt_sha256, 16_384)
    require(type(safe) is dict and set(safe) == {"study", "score_tape_sha256", *expected}
            and safe["study"] == WORKER_STUDY and prior.same_values({key: safe[key] for key in expected}, expected)
            and prior.matches(DIGEST, safe["score_tape_sha256"]), "new safe completion receipt or native runtime differs")
    digest = safe["score_tape_sha256"]
    tape = prior.signed_json(args.worker_dir / TAPE_NAME, digest, 4_194_304)
    require(type(tape) is dict and set(tape) == {"study", "records", *expected}
            and tape["study"] == TAPE_STUDY and prior.same_values({key: tape[key] for key in expected}, expected)
            and type(tape["records"]) is list and len(tape["records"]) == VIEWS,
            "new private result does not match the sealed envelope")
    return tape["records"], digest


def run(args):
    require(JOB.fullmatch(args.worker_job) and args.worker_job != OLD_JOB and DIGEST.fullmatch(args.worker_receipt_sha256),
            "one distinct completed native job and independent receipt are required")
    prior.owner_directory(args.out.parent)
    require(not os.path.lexists(args.out), "fresh protected aggregate path required")
    for module, digest in EXPECTED_DEPENDENCIES:
        archive.authenticate_document(Path(module.__file__), digest)
    response = load_response(args.response_helper)
    stock = response.load_stock_helper(args.stock_helper)
    native = stock.load_native_helper(args.native_helper)
    validate_stage(stock, args.stage_manifest, args.stage_sha256, args.protocol, args.protocol_sha256, __file__)
    archive.authenticate_document(args.protocol, args.protocol_sha256)
    old_grade(stock, args.old_grade, issuance_sha=OLD_ISSUANCE)
    archive.authenticate_document(args.old_protocol, OLD_PROTOCOL)
    archive.authenticate_document(args.old_role_stage_manifest, OLD_ROLE_STAGE)
    archive.authenticate_document(args.old_worker_stage_manifest, OLD_WORKER_STAGE)

    historical = SimpleNamespace(
        role_dir=args.role_dir, stock_dir=args.old_worker_dir,
        issuance_sha256=OLD_ISSUANCE, role_stage_sha256=OLD_ROLE_STAGE, protocol_sha256=OLD_PROTOCOL,
        worker_stage_sha256=OLD_WORKER_STAGE, worker_receipt_sha256=OLD_WORKER_RECEIPT,
        native_helper_sha256=prior.NATIVE_HELPER_SHA256, job=OLD_JOB)
    pins, rows, prefill, new_key = archive.admit_issuance(historical)
    require(prefill is True, "original Ohio role lacks its sealed prefilled arm")
    archived, wire_ids, archived_pin = archive.admit_worker(historical, pins, rows, prefill)
    require(archived_pin == OLD_WORKER_TAPE, "score tape differs from the published Ohio grade")
    records, new_tape_pin = authenticate_new(args, stock, native, pins["worker_wire_sha256"], rows)
    verified = verify_replay(records, archived, wire_ids)

    counties, preceding_key = fmt.admit_prior_reservations(
        args.prior_issuance, args.prior_grade, args.prior_orientation)
    require(new_key != preceding_key, "original Ohio role reuses predecessor nomination key")
    raw_orientation = prior.signed_json(args.role_dir / "owner" / "orientation.private.json",
                                       pins["owner_orientation_sha256"], 1_048_576)
    orientation = earlier.owner_views(raw_orientation, counties, prefill)
    result = summarize(verified, orientation, wire_ids)
    result["provenance"] = {
        "protocol_sha256": args.protocol_sha256, "geometry_stage_sha256": args.stage_sha256,
        "old_grade_sha256": OLD_GRADE, "old_issuance_sha256": OLD_ISSUANCE,
        "old_native_job": OLD_JOB, "old_native_worker_receipt_sha256": OLD_WORKER_RECEIPT,
        "old_native_score_tape_sha256": OLD_WORKER_TAPE, "geometry_native_job": args.worker_job,
        "geometry_worker_receipt_sha256": args.worker_receipt_sha256,
        "geometry_worker_tape_sha256": new_tape_pin, "model": prior.MODEL_IDENTITY,
        "native_precision": prior.NATIVE_PRECISION, "old_primary_cells_authenticated_before_orientation": True,
        "owner_grade_job": os.environ.get("SLURM_JOB_ID") or None,
    }
    return issue_ohio_engineering.exclusive_write(args.out, result)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("role-dir", "worker-dir", "old-worker-dir", "old-role-stage-manifest", "old-worker-stage-manifest",
                 "old-protocol", "old-grade", "prior-issuance", "prior-grade", "prior-orientation", "protocol",
                 "stage-manifest", "stock-helper", "native-helper", "response-helper", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("worker-job", "worker-receipt-sha256", "protocol-sha256", "stage-sha256"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    try:
        pin = run(args)
    except (OSError, ValueError, KeyError, TypeError, IndexError, UnicodeError) as error:
        raise SystemExit(f"Ohio owner readout geometry stopped before aggregate release ({type(error).__name__}).") from None
    print(pin, args.out.name)


if __name__ == "__main__":
    main()
