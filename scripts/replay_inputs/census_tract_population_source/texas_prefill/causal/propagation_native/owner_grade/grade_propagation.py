"""Authenticate three blind Texas native shards, then independently grade owner labels."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import subprocess
from types import FunctionType

import reduce_propagation as analysis
import verify_propagation as check


STUDY = "kam-census-texas-propagation-owner-grade-v1"
OWNER_STUDY = "kam-census-texas-propagation-owner-v1"
WORKER_STUDY = "kam-census-texas-propagation-native-worker-v1"
TAPE_STUDY = "kam-census-texas-propagation-native-tape-v1"
PROTOCOL = "023d105c55c99d89c266ca2f998c2a952d7e3e785b81ee65c6d2c213cfe6fa2b"
SOURCE_PROTOCOL = "70053b728b9b4b279a5a0f3973df623bef3a5b30675ec70794b4c5509e4d7b1d"
SOURCE_STAGE = "a86c0e51ce675a998684a32df0e6ae5f1d6b0a4c0fdbc77f2af2bd222c1b248a"
SOURCE_ISSUANCE = "887d6a9acaeae1a6791d8b98c3daea79545d2ad19fdacf162c44deac05e8bb99"
SOURCE_WIRE = "59bdaa07e3dd30cf78b2830b47da1fc4be1da98e3a5b65da337a6d90ade2d222"
SOURCE_OWNER = "7058ca9fd3cda75f0f3c5d2e5a102c4c6cc6edbdd2af1b7273d34a141e68915f"
SOURCE_JOB = "54269179"
NATIVE_HELPER = "5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4"
NATIVE_STAGE = "a77910fefc6c848a6ba8b9b95c35c953adb27724657c68f1771dd7a292f4df81"
ORIGINAL_GRADE = "c407f3e757d760f725d9ee5a019da8ddd58a0d1db6caedf97d3c192a39abef80"
ORIGINAL_WIRE = "49fdcba8079106b97a95c2dfeb174dbb13d5fc2e12cf94d105660652d2a83926"
ACCOUNTS = ("joel.harley", "uf-dsi")
require = analysis.require


def owned(path):
    mode = path.lstat()
    return stat.S_ISDIR(mode.st_mode) and mode.st_uid == os.geteuid() and stat.S_IMODE(mode.st_mode) in (0o700, 0o2700)


def fields(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs), "duplicate signed field")
    return out


def bounded_bytes(path, pin, maximum, *, private):
    require(type(pin) is str and check.HEX.fullmatch(pin), "exact external file digest required")
    if private:
        require(owned(path.parent), "sealed owner parent required")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as raw:
        before = os.fstat(raw.fileno())
        require(stat.S_ISREG(before.st_mode) and 0 < before.st_size <= maximum
                and (not private or (stat.S_IMODE(before.st_mode) == 0o600 and before.st_uid == os.geteuid()
                                     and before.st_nlink == 1)), "sealed file type, size or ownership changed")
        content = raw.read(maximum+1)
        after = os.fstat(raw.fileno())
        require(len(content) == before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
                and before.st_ctime_ns == after.st_ctime_ns and sha256(content).hexdigest() == pin,
                "bounded file did not match its independently supplied digest")
    return content


def read_json(path, pin, maximum, *, private=True):
    return json.loads(bounded_bytes(path, pin, maximum, private=private), object_pairs_hook=fields)


def file_pin(path):
    return sha256(path.read_bytes()).hexdigest()


def admit_stage(args):
    require(owned(args.out.parent) and not os.path.lexists(args.out) and check.JOB.fullmatch(args.grade_job)
            and args.out.name == f"propagation-grade-{args.grade_job}.safe.json"
            and type(args.array_job) is str and check.JOB.fullmatch(args.array_job) and args.grade_job != args.array_job
            and args.native_stage_sha256 == NATIVE_STAGE, "invalid independent owner grade paths, native stage, or job IDs")
    bounded_bytes(args.protocol, PROTOCOL, 65536, private=False)
    header = bounded_bytes(args.grade_stage_manifest, args.grade_stage_sha256, 65536, private=False).decode("ascii")
    entries = [line.split("  ", 1) for line in header.splitlines()]
    require(all(len(item) == 2 and check.HEX.fullmatch(item[0]) and Path(item[1]).name == item[1] for item in entries),
            "grade source manifest must name exact flat projected sources")
    pins = {name: pin for pin, name in entries}
    require(len(pins) == len(entries), "grade source manifest contains duplicate entries")
    root = args.grade_stage_manifest.resolve().parent
    for name, pin in pins.items():
        bounded_bytes(root/name, pin, 131072, private=False)
    for module_path in (__file__, analysis.__file__, check.__file__):
        path = Path(module_path).resolve()
        require(path.parent == root and pins.get(path.name) == file_pin(path), "running verifier is outside the locked owner grade")


def admit_source(args, wire_module):
    source = read_json(args.issuance, SOURCE_ISSUANCE, 65536, private=False)
    require(source["study"] == "kam-census-texas-propagation-source-v1" and source["job_id"] == SOURCE_JOB
            and source["protocol_sha256"] == SOURCE_PROTOCOL and source["stage_sha256"] == SOURCE_STAGE
            and source["prior_roles_by_counties"] == [48, 24, 24, 24] and source["issued_families_by_target_row"] == [6]*4
            and source["issued_views"] == source["target_swaps"] == 864 and source["equal_target_swaps"] == 432
            and source["fixed_late_sites"] == list(analysis.SITES) and source["geometry_pass"] is True
            and source["old_confirmation_reserved_membership_only"] is True
            and all(source[name] is False for name in ("model_run", "prediction_tape_opened", "individual_records_exported",
                                                       "old_orientation_label_arrays_decoded", "old_confirmation_geometry_read",
                                                       "old_confirmation_role_modified", "confirmation_model_inputs_opened_or_regenerated"))
            and source["artifacts"] == {"propagation_wire_sha256": SOURCE_WIRE, "propagation_orientation_sha256": SOURCE_OWNER},
            "sealed source does not bind this exact propagation role")
    wire = read_json(args.wire, SOURCE_WIRE, 4*1024**2)
    cases = check.wire_cases(wire, wire_module)
    return cases, tuple(item["id"] for item in wire["rows"])


def selected_workers(args):
    require(len(args.worker) == 3 and {part for part, _, _ in args.worker} == {"0", "1", "2"}
            and all(check.JOB.fullmatch(raw) and check.HEX.fullmatch(pin) for _, raw, pin in args.worker),
            "must supply one independent successful task pin per registered shard")
    workers = {int(part): (raw, pin) for part, raw, pin in args.worker}
    require(len({row[1] for row in workers.values()}) == 3 and args.grade_job not in {row[0] for row in workers.values()},
            "worker receipts must be independent of one another and this CPU grade")
    return workers


def check_slurm(args, workers):
    accounting = subprocess.run(("sacct", "-X", "-n", "-P", "-j", args.array_job,
                                 "-o", "JobID%30,JobIDRaw%30,State,ExitCode,Account,Partition,AllocTRES"),
                                check=True, capture_output=True, text=True, timeout=30).stdout
    check.accounting_matches(accounting, args.array_job, {i: worker[0] for i, worker in workers.items()}, args.worker_account)


def equal_header(value, required, additions):
    return check.exact(value, set(required) | set(additions)) and all(
        value[name] == expected and type(value[name]) is type(expected) for name, expected in required.items())


def admit_shard(args, native, index, raw, worker_pin, cases):
    directory = args.worker_root / f"propagation-{args.array_job}-{index}"
    require(owned(directory), "worker result must be the exact protected native run directory")
    _, widths = check.support(cases)
    expected = {
        "phase": "blind_propagation", "job_id": raw, "array_job_id": args.array_job, "shard_index": index,
        "families": 8, "views": 288, "target_edges": 288, "equal_edges": 144, "layers": [8, 16],
        "option_token_ids": list(analysis.CHOICES), "protocol_sha256": PROTOCOL, "stage_sha256": args.native_stage_sha256,
        "source_issuance_sha256": SOURCE_ISSUANCE, "source_wire_sha256": SOURCE_WIRE, "native_helper_sha256": NATIVE_HELPER,
        "precision": native.REFERENCE_PRECISION, "model_receipt_sha256": native.MODEL_RECEIPT,
        "tokenizer_sha256": native.TOKENIZER_PIN, "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN,
        "native_forward_count": 9232, "head_reprojection_count": 4, "support_widths": widths,
        "owner_orientation_opened": False, "confirmation_opened": False, "hidden_states_serialized": False,
    }
    receipt = read_json(directory/"propagation-worker.safe.json", worker_pin, 16384)
    require(equal_header(receipt, expected, ("study", "score_tape_sha256", "fidelity"))
            and receipt["study"] == WORKER_STUDY and type(receipt["score_tape_sha256"]) is str
            and check.HEX.fullmatch(receipt["score_tape_sha256"])
            and check.exact(receipt["fidelity"], {*check.FIDELITY_FIXED, "zero_site_checks"})
            and all(type(value) is int for value in receipt["fidelity"].values()), "blind native receipt drift")
    tape_pin = receipt["score_tape_sha256"]
    tape = read_json(directory/"propagation-tape.private.json", tape_pin, 32*1024**2)
    require(equal_header(tape, expected | {"fidelity": receipt["fidelity"]}, ("study", "records"))
            and tape["study"] == TAPE_STUDY and all(type(value) is int for value in tape["fidelity"].values()),
            "private native tape does not match its exact execution header")
    records, counts = check.verify_records(cases, tape["records"])
    require(receipt["fidelity"] == counts, "worker fidelity counts do not match independent blind verification")
    return records, {"shard_index": index, "raw_job_id": raw, "worker_receipt_sha256": worker_pin, "worker_tape_sha256": tape_pin,
                     "fidelity": counts, "native_forward_count": 9232, "head_reprojection_count": 4}


def authenticate_before_labels(args, native, cases):
    require(owned(args.worker_root), "protected worker result root required")
    jobs = selected_workers(args)
    check_slurm(args, jobs)
    expected_shards = check.split_cases(cases)
    records, receipts = {}, []
    for index in check.SHARDS:
        raw, pin = jobs[index]
        verified, receipt = admit_shard(args, native, index, raw, pin, expected_shards[index])
        require(not records.keys() & verified.keys(), "an opaque source family appears in more than one worker shard")
        records.update(verified)
        receipts.append(receipt)
    require(records.keys() == {case.id for case in cases} and sum(row["native_forward_count"] for row in receipts) == 27696,
            "partial propagation tape cannot open the new typed orientation")
    return records, receipts


def owner_labels(args, cases, ids, previous):
    require(args.orientation.name == "orientation.private.json" and args.orientation.parent.name == "propagation-owner",
            "only the defined new propagation owner role may be opened")
    raw = read_json(args.orientation, SOURCE_OWNER, 1024**2)
    roles = previous.source_renderer.texas_roles()
    _, _, _, numerical = previous.source_renderer.load_dependencies()
    codec = numerical.NumericalCodec(args.model_root)
    original = previous.admit_labels
    rebound = FunctionType(original.__code__, original.__globals__ | {"OWNER_STUDY": OWNER_STUDY}, "typed_propagation_orientation")
    labels = rebound(raw, list(ids), cases, roles, codec)
    for case in cases:
        for input_ids in case.views.values():
            text = codec.user_text(input_ids[:-2])
            last = text.rsplit("\n", 1)[-1]
            match = roles.MENU.fullmatch(last)
            require(match and match[1] == "C", "owner independent menu C line is not the typed grammar")
            start = len(text)-len(last)+match.start(2)
            stop = len(text)-len(last)+match.end(2)
            encoded = codec.encode(text)
            require(tuple(encoded.ids) == tuple(input_ids[:-2])
                    and roles.payload_words(encoded.offsets, (start, stop))[1]-1 == case.late_sites["last_menu_token"],
                    "independently derived menu C final numeric token changed")
    return labels


def run(args):
    import grade_residual as previous
    import wire_contract as legacy_wire

    admit_stage(args)
    require(file_pin(Path(previous.__file__)) == ORIGINAL_GRADE and file_pin(Path(legacy_wire.__file__)) == ORIGINAL_WIRE
            and file_pin(Path(previous.typed.__file__)) == previous.TYPED_SHA
            and file_pin(Path(previous.source_renderer.__file__)) == previous.RENDERER_SHA
            and file_pin(args.native_helper) == NATIVE_HELPER, "original authenticated owner orientation and native scorer dependencies changed")
    native = previous.worker.load_native(args.native_helper)
    cases, ids = admit_source(args, legacy_wire)
    records, receipts = authenticate_before_labels(args, native, cases)
    labels = owner_labels(args, cases, ids, previous)
    report = {"study": STUDY, "grade_job": args.grade_job, "native_array_job": args.array_job, "native_account": args.worker_account,
              "native_stage_sha256": args.native_stage_sha256, "grade_stage_sha256": args.grade_stage_sha256, "protocol_sha256": PROTOCOL,
              "source_job": SOURCE_JOB, "source_issuance_sha256": SOURCE_ISSUANCE, "source_wire_sha256": SOURCE_WIRE,
              "owner_orientation_sha256": SOURCE_OWNER, "native_workers": receipts, "model_receipt_sha256": native.MODEL_RECEIPT,
              "tokenizer_sha256": native.TOKENIZER_PIN, "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN,
              "precision": native.REFERENCE_PRECISION, "core_native_forward_count": 27648, "support_native_forward_count": 48,
              "head_reprojection_count": 12, "all_native_shards_authenticated_before_labels": True,
              "confirmation_opened": False, "individual_records_exported": False, "analysis": analysis.summarize(cases, records, labels)}
    return native.write_once(args.out, report)


def main():
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    for name in ("protocol", "grade-stage-manifest", "issuance", "wire", "orientation", "model-root", "native-helper", "worker-root", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    for name in ("grade-stage-sha256", "native-stage-sha256", "array-job"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--worker-account", choices=ACCOUNTS, required=True)
    p.add_argument("--worker", nargs=3, action="append", required=True, metavar=("INDEX", "RAW_JOB", "SAFE_SHA256"))
    args = p.parse_args()
    args.grade_job = os.environ.get("SLURM_JOB_ID", "")
    try:
        require(os.environ.get("SLURM_JOB_PARTITION") == "hpg-default" and os.environ.get("SLURM_JOB_ACCOUNT") == "uf-dsi"
                and not os.environ.get("SLURM_JOB_GPUS"), "independent owner CPU-only execution required")
        fingerprint = run(args)
    except (ValueError, OSError, KeyError, TypeError, IndexError, UnicodeError, subprocess.SubprocessError, ImportError) as error:
        raise SystemExit(f"Texas propagation owner grade stopped ({type(error).__name__}).") from None
    print(fingerprint, args.out.name)


if __name__ == "__main__":
    main()
