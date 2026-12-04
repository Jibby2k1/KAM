"""Independent owner grade of the new blind Texas layer-8 replication role."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from types import FunctionType

import grade_ohio_stock as typed
import issue_texas_prefill as source_renderer

import residual_worker as worker
from reduce_residual import CHOICES, summarize, verify_tape
from wire_contract import exact, require, validate_wire


STUDY = "kam-census-texas-layer8-replication-grade-v1"
OWNER_STUDY = "kam-census-texas-layer8-replication-owner-v1"
OWNER_PIN = "8d85c66ee2123c6a4e59b34a5cbdbdbadd72368ec8d1c07bdc02bcd65a88faf9"
SOURCE_JOB = worker.SOURCE_JOB
SOURCE_STAGE = worker.SOURCE_STAGE_SHA256
TYPED_SHA = "a6cd534fbaa74cc7871fd48768e3021790eb429a7bac46ac0c2c281f3718a4b2"
RENDERER_SHA = "7e5d5cef6501c1cce86e148d1070b4bf000d94b67f4ffa45c018de0730d78111"
JOB = re.compile(r"[1-9][0-9]*\Z", re.ASCII)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(native, path, pin, maximum, *, private=False):
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= maximum,
            "invalid size or file type for sealed admission")
    return json.loads(native.signed(path, pin, owner_private=private), object_pairs_hook=native.unique_fields)


def admit_source(args, native):
    require(args.issuance_sha256 == worker.SOURCE_ISSUANCE and args.wire_sha256 == worker.REPLICATION_WIRE,
            "source grade references a different Texas discovery role")
    issued = read_json(native, args.issuance, args.issuance_sha256, 65536)
    require(issued["study"] == worker.SOURCE_STUDY and issued["job_id"] == SOURCE_JOB
            and issued["stage_sha256"] == SOURCE_STAGE and issued["geometry_pass"] is True
            and issued["reserved_counts"] == [48, 24, 24] and issued["families_by_position"] == [6]*4
            and issued["model_views_issued"] == 864 and issued["confirmation_opened_or_regenerated"] is False
            and issued["old_confirmation_role_modified"] is False and issued["model_run"] is False
            and issued["prediction_tape_opened"] is False
            and issued["artifacts"]["replication_wire_sha256"] == args.wire_sha256
            and issued["artifacts"]["replication_orientation_sha256"] == OWNER_PIN,
            "source receipt does not bind the approved opaque discovery data and disjoint orientation")
    wire = read_json(native, args.wire, args.wire_sha256, 4*1024**2, private=True)
    cases = validate_wire(wire)
    return cases, [row["id"] for row in wire["rows"]]


def metadata(args, native, cases):
    supports, widths = worker.support_cases(cases)
    expected = {"job_id": args.score_job, "phase": "blind_replication_layer8", "families": 24, "views": 864,
                "layers": [8], "primary_layer": 8, "option_token_ids": list(CHOICES),
                "protocol_sha256": args.protocol_sha256, "stage_sha256": args.stage_sha256,
                "source_issuance_sha256": args.issuance_sha256, "source_wire_sha256": args.wire_sha256,
                "native_helper_sha256": worker.NATIVE_HELPER_SHA256, "precision": native.REFERENCE_PRECISION,
                "model_receipt_sha256": native.MODEL_RECEIPT, "tokenizer_sha256": native.TOKENIZER_PIN,
                "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN, "support_widths": widths,
                "support_native_scores_exact": True, "support_self_copy_exact": True, "support_readout_donor_exact": True,
                "owner_orientation_opened": False, "confirmation_opened": False, "hidden_states_serialized": False}
    return expected, supports


def equal_header(actual, wanted, extra):
    return type(actual) is dict and set(actual) == set(wanted) | set(extra) and all(
        actual[name] == value and type(actual[name]) is type(value) for name, value in wanted.items())


def admit_native(args, native, cases):
    require(args.worker_dir.is_dir() and native.owner_directory(args.worker_dir) and JOB.fullmatch(args.score_job)
            and args.worker_dir.name == f"layer8-native-{args.score_job}", "worker result not a distinct owner-native execution")
    expected, supports = metadata(args, native, cases)
    receipt = read_json(native, args.worker_dir / "layer8-worker.safe.json", args.worker_receipt_sha256,
                        16384, private=True)
    require(equal_header(receipt, expected, ("study", "score_tape_sha256", "native_forward_count"))
            and receipt["study"] == worker.WORKER_STUDY and native.is_digest(receipt["score_tape_sha256"])
            and type(receipt["native_forward_count"]) is int
            and 5_192 <= receipt["native_forward_count"] <= worker.MAIN_FORWARDS+worker.SUPPORT_FORWARDS,
            "score receipt runtime, source or support canary metadata differs")
    contents = read_json(native, args.worker_dir / "layer8-replication.private.json",
                         receipt["score_tape_sha256"], 32*1024**2, private=True)
    require(equal_header(contents, expected | {"native_forward_count": receipt["native_forward_count"]},
                         ("study", "records")) and contents["study"] == worker.TAPE_STUDY,
            "private tape does not match the exact worker receipt")
    verified = verify_tape(cases, contents["records"], supports)
    require(verified.forwards == receipt["native_forward_count"], "independently reconstructed native forward count differs")
    return verified, receipt


def decode_geometry(text, header, roles, codec):
    spans, payloads = [], []
    start = len(header)
    require(text.startswith(header), "native prompt header differs from the fixed source")
    offsets = codec.encode(text).offsets
    for _ in range(4):
        end = text.index("\n", start)
        number = text.rindex(" ", start, end)+1
        spans.append(roles.payload_words(offsets, (start, end+1)))
        payloads.append(roles.payload_words(offsets, (number, end)))
        start = end+1
    return tuple(spans), tuple(payloads)


def admit_labels(raw, wire_ids, cases, roles, codec):
    """Independently rebuild typed labels and verify that rendered words bind them."""
    project = typed.source_role
    independent = FunctionType(project.__code__, project.__globals__ | {
        "STUDY": OWNER_STUDY, "FAMILIES": 24, "VIEWS": 864, "OPTIONS": CHOICES,
        "FOUR_POSITION_COUNTS": (6, 6, 6, 6), "COUNTY": roles.COUNTY, "TRACT": roles.GEOID,
    }, "typed_discovery_label_projection")
    labels = independent(raw)
    require(list(labels) == wire_ids, "exact global discovery wire/owner orientation file order differs")
    families = {item["family"]: item for item in raw["source_families"]}
    require(set(families) == {case.id for case in cases}, "discovery orientation has a distinct family roster")
    for case in cases:
        source = families[case.id]
        payloads = tuple(row["header_population"] for row in source["carrier_rows"])
        target_code = source["carrier_rows"][0]["code"]
        foil = source["foil_row"]
        baseline_printed = None
        for identity, tokens in case.views.items():
            family, assignment, order, expected, position = labels[identity]
            require(family == case.id and position == case.target_row, "assigned owner printed row differs from blind geometry")
            text = codec.user_text(tokens[:-2])
            shown, query, options, answer = roles.independent_read(text)
            expected_table = {row["code"]: payloads[j]
                              for row, j in zip(source["carrier_rows"], typed.ASSIGNMENTS[assignment], strict=True)}
            expected_table[foil["code"]] = foil["header_population"]
            printed = tuple(shown)
            if baseline_printed is None:
                baseline_printed = printed
            require(query == target_code and printed[position] == target_code and shown == expected_table
                    and printed == baseline_printed and options == tuple(payloads[j] for j in order) and answer == expected
                    and decode_geometry(text, roles.HEADER, roles, codec) == (case.row_spans, case.value_spans),
                    "blind rendered source, typed menu order, or independently rebuilt banks differ")
    return labels


def run(args):
    native = worker.load_native(args.native_helper)
    require(digest(Path(typed.__file__)) == TYPED_SHA and digest(Path(source_renderer.__file__)) == RENDERER_SHA,
            "independent source role reader differs from exact approved dependency")
    worker.verify_stage(args, native)
    root = args.stage_manifest.resolve().parent
    manifest = native.signed(args.stage_manifest, args.stage_sha256).decode("ascii")
    for module in (__file__, summarize.__code__.co_filename):
        path = Path(module).resolve()
        require(path.parent == root and f"{digest(path)}  {path.name}" in manifest.splitlines(),
                "the exact owner release code is not in the execution source manifest")
    require(native.owner_directory(args.out.parent) and not os.path.lexists(args.out)
            and JOB.fullmatch(args.score_job) and JOB.fullmatch(args.grade_job) and args.grade_job != args.score_job,
            "one exact independent owner CPU output is required")
    cases, ids = admit_source(args, native)
    verified, receipt = admit_native(args, native, cases)

    role_dir = args.orientation.parent
    require(args.orientation.name == "orientation.private.json" and role_dir.name == "replication-owner"
            and native.owner_directory(role_dir), "only the sealed owner discovery orientation may be opened")
    orientation = read_json(native, args.orientation, OWNER_PIN, 1024**2, private=True)
    roles = source_renderer.texas_roles()
    _, _, _, numerical = source_renderer.load_dependencies()
    codec = numerical.NumericalCodec(args.model_root)
    labels = admit_labels(orientation, ids, cases, roles, codec)
    analysis = summarize(verified, labels)
    report = {
        "study": STUDY, "scope": "Texas layer-8 residual transport, independent replication counties and fixed Answer interface",
        "score_job": args.score_job, "grade_job": args.grade_job, "source_job": SOURCE_JOB,
        "protocol_sha256": args.protocol_sha256, "stage_sha256": args.stage_sha256,
        "source_issuance_sha256": args.issuance_sha256, "source_wire_sha256": args.wire_sha256,
        "replication_orientation_sha256": OWNER_PIN, "worker_receipt_sha256": args.worker_receipt_sha256,
        "worker_tape_sha256": receipt["score_tape_sha256"], "model_receipt_sha256": native.MODEL_RECEIPT,
        "tokenizer_sha256": native.TOKENIZER_PIN, "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN,
        "precision": native.REFERENCE_PRECISION, "native_forward_count": verified.forwards,
        "both_technical_support_cases_passed": True, "native_tape_verified_before_owner_labels": True,
        "confirmation_opened": False, "individual_records_exported": False,
        "analysis": analysis,
    }
    return native.write_once(args.out, report)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("wire", "issuance", "native-helper", "protocol", "stage-manifest", "model-root",
                 "orientation", "worker-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("wire-sha256", "issuance-sha256", "protocol-sha256", "stage-sha256", "score-job", "worker-receipt-sha256"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    args.grade_job = os.environ.get("SLURM_JOB_ID", "")
    try:
        pin = run(args)
    except (ValueError, OSError, KeyError, TypeError, IndexError, UnicodeError) as error:
        raise SystemExit(f"Texas owner layer-8 replication grade stopped ({type(error).__name__}).") from None
    print(pin, args.out.name)


if __name__ == "__main__":
    main()
