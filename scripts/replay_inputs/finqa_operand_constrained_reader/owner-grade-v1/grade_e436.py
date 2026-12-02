"""Owner-only exact arithmetic treatment and sham score for all 230 E436 triplets."""

from argparse import ArgumentParser
from pathlib import Path
import re

from arithmetic_e436 import AUTHOR_SHA, load_author
from custody_e436 import (E429_EXPOSURE, E429_SOURCE, INPUT_PIN, INFERENCE_WIRE, KEY_PIN, NATIVE, OWNER_WIRE,
                           PACKET, PROTOCOL, QUALIFICATION, audit_report_separated, doc, load_inputs,
                           load_predictions, owner_join, qualify, verify_header, verify_inference_counts)
from e424_io import Stop, encode, need, read_bytes, stage_lock, write_new
from reduction_e436 import grade

STUDY = "kam-finqa-operand-owner-grade-e436-v1"
HERE = Path(__file__).resolve().parent
MANIFEST = "E436_GRADE_STAGE.sha256"
PARSER = "2048c2227a90311353c48864fbd5c1d39040f37bf0e2850b69fc27bd5774c40b"
FILES = {"PROSPECTIVE_E436.md", "e424_io.py", "program_readout.py", "arithmetic_e436.py", "custody_e436.py",
         "reduction_e436.py", "grade_e436.py", "fixture_e436.py", "GENERATED_GRADE_E436.safe.json",
         "HANDOFF_GRADE_E436.md"}


def verify_stage(expected):
    members = stage_lock(HERE, MANIFEST, expected, FILES)
    need(members["PROSPECTIVE_E436.md"] == PROTOCOL and members["program_readout.py"] == PARSER,
         "e436-frozen-protocol-and-parser")


def checked_job(job):
    if job is None:
        return None
    need(re.fullmatch(r"[1-9][0-9]{0,11}(?:_[0-9]{1,6})?", job) is not None,
         "e436-registered-job-receipt-shape")
    return job


def ingress(args):
    base = doc(args.qualification_safe, QUALIFICATION)
    packet = doc(args.packet_safe, PACKET)
    wires = qualify(base, packet)
    need(wires == {INFERENCE_WIRE: INPUT_PIN, OWNER_WIRE: KEY_PIN}, "e436-exact-native-packet-pins")
    header = doc(args.prediction_safe, args.prediction_safe_sha256)
    verify_header(header, args.inference_stage_sha256, INPUT_PIN)
    inputs = load_inputs(read_bytes(args.inference_wire, INPUT_PIN, 8 * 1024**2))
    raw = read_bytes(args.predictions, header["predictions_sha256"], 8 * 1024**2)
    preds = load_predictions(raw, inputs)
    verify_inference_counts(header, inputs, preds)
    return header, inputs, preds


def run(args):
    verify_stage(args.grade_stage_sha256)
    need(args.output.is_absolute() and args.output.parent == args.output.parent.resolve()
         and not args.output.exists() and not args.output.is_symlink(), "e436-fresh-owner-grade-output")
    need((args.e429_source_safe is None) == (args.e429_exposure is None), "e436-source-separated-paired-inputs")
    header, inputs, preds = ingress(args)
    reader_job = checked_job(args.reader_job_id)
    grade_job = checked_job(args.grade_job_id)
    executor = load_author(args.author_code)
    # The only entry point that opens owner targets starts after authenticated full reader ingress.
    private_keys = read_bytes(args.owner_key, KEY_PIN, 8 * 1024**2)
    cases = owner_join(private_keys, inputs, preds, executor)
    sensitivity = None
    if args.e429_source_safe is not None:
        source = doc(args.e429_source_safe, E429_SOURCE)
        exposure = doc(args.e429_exposure, E429_EXPOSURE, 1024 * 1024, private=True)
        sensitivity = audit_report_separated(source, exposure, cases)
    result = grade(executor, cases, sensitivity)
    need(result["case_count"] == NATIVE.cases and result["component_count"] == NATIVE.components,
         "e436-complete-intent-to-grade-denominator")
    envelope = {"study": STUDY, "protocol_sha256": PROTOCOL, "grade_stage_sha256": args.grade_stage_sha256,
                "inference_stage_sha256": args.inference_stage_sha256,
                "qualification_safe_sha256": QUALIFICATION, "released_packet_safe_sha256": PACKET,
                "prediction_receipt_sha256": args.prediction_safe_sha256, "predictions_sha256": header["predictions_sha256"],
                "role_oblivious_inference_input_sha256": INPUT_PIN, "author_executor_sha256": AUTHOR_SHA,
                "receipt_jobs": {"inference_slurm": reader_job, "grade_slurm": grade_job},
                "native_views": NATIVE.views, "runtime": header["runtime"], "generation": header["generation"],
                "scope": "restricted true-or-sham single binary arithmetic inside the E434 publisher-test sensitivity",
                "shared_official_test_source_sensitivity": True, "e429_independent_transfer_gate_changed": False,
                "fixture_or_native_consumed": "registered owner-local sensitivity",
                "owner_key_opened_after_all_authenticated_prediction_rows": True,
                "author_execution_uses_pinned_executor_on_empty_table": True,
                "operation_scope": ["add", "subtract", "multiply", "divide"],
                "exact_reference_grounded_scope": (
                    "role-specific reference operator and two numeric values; commutativity for add/multiply; "
                    "edited operand anchored by E434 source qualification"),
                "independent_fraction_rounding_is_diagnostic": True,
                "same_operand_completion_used_against_both_targets": True,
                "original_accuracy_conditioning_is_secondary": True, "aggregate_only": True,
                **result}
    return write_new(args.output, encode(envelope))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("qualification-safe", "packet-safe", "inference-wire", "prediction-safe", "predictions",
                 "owner-key", "author-code", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("grade-stage-sha256", "inference-stage-sha256", "prediction-safe-sha256"):
        parser.add_argument("--" + name, required=True)
    for name in ("e429-source-safe", "e429-exposure"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--reader-job-id")
    parser.add_argument("--grade-job-id")
    try:
        print(run(parser.parse_args()))
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, OverflowError):
        raise SystemExit("e436-owner-grade-custody-or-schema") from None


if __name__ == "__main__":
    main()
