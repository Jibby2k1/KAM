"""Authenticate sealed Ohio format outputs, then release only the paired aggregate."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import stat

from issue_ohio_engineering import exclusive_write
import grade_ohio_stock as prior
import numerical_formats as fmt
import reduce_numerical_formats as grade
import response_stock as worker


PROSPECT_SHA256 = "b8abdd3b9818ce18b88376fa2633bfd7282f0c52cf4e0e50000cdae577d5e22b"
ISSUANCE_STUDY = "kam-ohio-response-format-issuance-v1"
require = grade.require


def authenticate_document(path, digest):
    require(prior.matches(prior.PIN, digest), "authority document requires an independent digest")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= 1_048_576, "invalid authority document")
        content = source.read(info.st_size+1)
    require(len(content) == info.st_size and sha256(content).hexdigest() == digest,
            "authority document bytes differ from the externally pinned receipt")


def admit_issuance(args):
    prior.owner_directory(args.role_dir)
    issuance = prior.signed_json(args.role_dir/"issuance.safe.json", args.issuance_sha256, 131_072)
    require(prior.shape(issuance, "study job_id scope protocol_sha256 stage_sha256 prior_issuance_sha256 "
                        "prior_grade_sha256 prior_orientation_sha256 reserved_old_counties source_projection geometry "
                        "formats geometry_pass view_count failure_category artifacts texas_role_issued held_role_issued "
                        "any_individual_records_exported model_run old_prediction_tape_opened")
            and issuance["study"] == ISSUANCE_STUDY and issuance["scope"] == "Ohio outcome-disjoint engineering"
            and prior.matches(prior.JOB, issuance["job_id"]) and issuance["stage_sha256"] == args.role_stage_sha256
            and issuance["protocol_sha256"] == args.protocol_sha256
            and issuance["prior_issuance_sha256"] == fmt.PRIOR_ISSUANCE_SHA256
            and issuance["prior_grade_sha256"] == fmt.PRIOR_GRADE_SHA256
            and issuance["prior_orientation_sha256"] == fmt.PRIOR_OWNER_SHA256
            and issuance["reserved_old_counties"] == grade.FAMILIES and issuance["geometry_pass"] is True
            and issuance["view_count"] == grade.VIEWS and issuance["failure_category"] is None
            and all(issuance[name] is False for name in ("texas_role_issued", "held_role_issued",
                                                        "any_individual_records_exported", "model_run",
                                                        "old_prediction_tape_opened")),
            "native format role is unsealed, incomplete or outside the exact new Ohio scope")
    source, geometry, formats, pins = (issuance[key] for key in ("source_projection", "geometry", "formats", "artifacts"))
    require(type(source) is dict and all(source.get(key) == val for key, val in prior.SOURCE_BINDINGS.items())
            and source.get("protocol_sha256") == args.protocol_sha256 and source.get("texas_record_members_opened") is False
            and source.get("model_run") is False and type(geometry) is dict and geometry.get("state") == "Ohio"
            and geometry.get("source_passed") is True and geometry.get("model_executed") is False
            and geometry.get("selected_families") == geometry.get("required") == grade.FAMILIES
            and geometry.get("matched_position_counts") == list(prior.FOUR_POSITION_COUNTS)
            and geometry.get("option_ids") == list(fmt.OPTION_IDS)
            and prior.matches(prior.PIN, geometry.get("owner_key_sha256"))
            and prior.shape(pins, "worker_wire_sha256 owner_orientation_sha256")
            and all(prior.matches(prior.PIN, value) for value in pins.values()),
            "Ohio source authority or blinded custody differs")
    require(prior.shape(formats, "study complete_families views_per_format prefill_available unavailable_prefill_views "
                        "abc_option_ids prefill_option_ids decimal_max_new_tokens decimal_stop_ids "
                        "same_source_question_and_menu_tokens texas_role_issued model_run")
            and formats["study"] == fmt.STUDY and formats["complete_families"] == grade.FAMILIES
            and formats["views_per_format"] == grade.VIEWS and type(formats["prefill_available"]) is bool
            and prior.integer(formats["unavailable_prefill_views"], 0, grade.VIEWS+1)
            and formats["prefill_available"] is (formats["unavailable_prefill_views"] == 0)
            and formats["prefill_option_ids"] == (list(fmt.PREFILL_OPTIONS) if formats["prefill_available"] else None)
            and formats["abc_option_ids"] == list(fmt.OPTION_IDS)
            and formats["decimal_stop_ids"] == list(fmt.STOP_TOKENS)
            and formats["decimal_max_new_tokens"] == fmt.MAX_NUMERIC_TOKENS
            and formats["same_source_question_and_menu_tokens"] is True
            and formats["texas_role_issued"] is formats["model_run"] is False,
            "sealed response format availability or tokens differ from the approved assay")
    wire = prior.signed_json(args.role_dir/"worker"/"wire.private.json", pins["worker_wire_sha256"], 4_194_304)
    return pins, worker.validate_wire(wire, formats["prefill_available"]), formats["prefill_available"], geometry["owner_key_sha256"]


def admit_worker(args, pins, input_rows, prefill_available):
    native_modes = (fmt.ABC, fmt.PREFILL, fmt.DIRECT) if prefill_available else (fmt.ABC, fmt.DIRECT)
    widths = [len(row[fmt.ABC]) for row in input_rows]
    shortest = min(range(len(widths)), key=lambda n: (widths[n], n))
    longest = max(range(len(widths)), key=lambda n: (widths[n], n))
    expected = {
        "phase": "blind_response_formats", "protocol_sha256": args.protocol_sha256,
        "stage_sha256": args.worker_stage_sha256, "issuance_sha256": args.issuance_sha256,
        "wire_sha256": pins["worker_wire_sha256"], "native_helper_sha256": args.native_helper_sha256,
        "job_id": args.job, "model": prior.MODEL_IDENTITY, "native_precision": prior.NATIVE_PRECISION,
        "families": grade.FAMILIES, "views": grade.VIEWS, "canary_widths": [widths[shortest], widths[longest]],
        "canary_full_vocabulary_fp32_exact": True, "native_batch_size": 1, "native_sdpa_uncached": True,
        "native_flash_only": True, "owner_orientation_opened": False, "formats": list(native_modes),
        "option_token_ids": {arm: list(grade.OPTION_WORDS[arm]) for arm in native_modes if arm in grade.OPTION_WORDS},
        "decimal_stop_token_ids": list(fmt.STOP_TOKENS), "decimal_max_new_tokens": fmt.MAX_NUMERIC_TOKENS,
    }
    prior.owner_directory(args.stock_dir)
    safe = prior.signed_json(args.stock_dir/worker.SAFE_NAME, args.worker_receipt_sha256, 16_384)
    require(type(safe) is dict and set(safe) == {"study", "score_tape_sha256", "canary_compared_words", *expected}
            and safe["study"] == worker.SAFE_STUDY and prior.matches(prior.PIN, safe["score_tape_sha256"])
            and prior.same_values({key: safe[key] for key in expected}, expected),
            "completed native worker metadata, exact stage or Slurm identity differs")
    header, tape_pin = expected | {"canary_compared_words": safe["canary_compared_words"]}, safe["score_tape_sha256"]
    tape = prior.signed_json(args.stock_dir/worker.TAPE_NAME, tape_pin, 2_097_152)
    require(type(tape) is dict and set(tape) == {"study", "records", *header} and tape["study"] == worker.TAPE_STUDY
            and prior.same_values({key: tape[key] for key in header}, header)
            and type(tape["records"]) is list and len(tape["records"]) == grade.VIEWS,
            "private tape failed exact native-envelope parity")
    identifiers = tuple(row["id"] for row in input_rows)
    for name, row in zip(identifiers, tape["records"], strict=True):
        require(type(row) is dict and set(row) == {"id", *native_modes} and row["id"] == name
                and prior.shape(row[fmt.DIRECT], "generated_token_ids stop")
                and type(row[fmt.DIRECT]["generated_token_ids"]) is list
                and 1 <= len(row[fmt.DIRECT]["generated_token_ids"]) <= fmt.MAX_NUMERIC_TOKENS,
                "worker rows or all-or-none response formats fail the sealed ordering")
    compared = fmt.VOCAB_SIZE * (2*(len(native_modes)-1) +
                                sum(len(tape["records"][index][fmt.DIRECT]["generated_token_ids"])
                                    for index in (shortest, longest)))
    require(type(header["canary_compared_words"]) is int and header["canary_compared_words"] == compared,
            "two repeated full-vocabulary canaries no longer match their registered greedy lengths")
    return tape["records"], identifiers, tape_pin


def run(args):
    prior.owner_directory(args.out.parent)
    require(not os.path.lexists(args.out) and prior.matches(prior.JOB, args.job)
            and prior.matches(prior.PIN, args.worker_receipt_sha256)
            and args.protocol_sha256 == PROSPECT_SHA256 and args.native_helper_sha256 == prior.NATIVE_HELPER_SHA256,
            "unmatched protocol, native helper, job or aggregate path")
    authenticate_document(args.protocol, args.protocol_sha256)
    authenticate_document(args.role_stage_manifest, args.role_stage_sha256)
    authenticate_document(args.worker_stage_manifest, args.worker_stage_sha256)
    pins, input_rows, prefill, new_key_sha = admit_issuance(args)
    records, identifiers, tape_pin = admit_worker(args, pins, input_rows, prefill)
    old_counties, old_key_sha = fmt.admit_prior_reservations(args.old_issuance, args.old_grade, args.old_orientation)
    require(new_key_sha != old_key_sha, "new role reuses the previous owner key")
    codec = fmt.NumericalCodec(args.model_root)
    codec.verify_special_tokens()
    orientation = prior.signed_json(args.role_dir/"owner"/"orientation.private.json",
                                    pins["owner_orientation_sha256"], 1_048_576)
    result = grade.reduce_formats(orientation, records, wire_ids=identifiers, old_counties=old_counties,
                                  prefill_available=prefill, codec=codec)
    result.update({"job_id": args.job, "protocol_sha256": args.protocol_sha256,
                   "issuance_sha256": args.issuance_sha256, "role_stage_sha256": args.role_stage_sha256,
                   "worker_stage_sha256": args.worker_stage_sha256, "worker_receipt_sha256": args.worker_receipt_sha256,
                   "worker_tape_sha256": tape_pin, "model_identity": prior.MODEL_IDENTITY,
                   "native_precision": prior.NATIVE_PRECISION, "prior_issuance_sha256": fmt.PRIOR_ISSUANCE_SHA256,
                   "reducer_sha256": sha256(Path(grade.__file__).read_bytes()).hexdigest(),
                   "owner_grader_sha256": sha256(Path(__file__).read_bytes()).hexdigest()})
    return exclusive_write(args.out, result)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for path in ("role-dir", "stock-dir", "role-stage-manifest", "worker-stage-manifest", "protocol", "old-issuance",
                 "old-grade", "old-orientation", "model-root", "out"):
        cli.add_argument("--"+path, type=Path, required=True)
    for value in ("protocol-sha256", "role-stage-sha256", "worker-stage-sha256", "issuance-sha256",
                  "worker-receipt-sha256", "native-helper-sha256", "job"):
        cli.add_argument("--"+value, required=True)
    args = cli.parse_args()
    try:
        digest = run(args)
    except (OSError, ValueError, KeyError, TypeError, IndexError, UnicodeError) as error:
        raise SystemExit(f"Ohio response-format grade stopped before release ({type(error).__name__}).") from None
    print(digest, args.out.name)


if __name__ == "__main__":
    main()
