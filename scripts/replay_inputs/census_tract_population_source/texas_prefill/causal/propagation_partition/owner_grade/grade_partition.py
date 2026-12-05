"""Independent, receipt-closed owner grade for the Texas partition assay."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import grade_propagation as previous
import reduce_partition as analysis
import reduce_propagation as prior_analysis
import verify_partition as check
import verify_propagation as prior_check


PROTOCOL = "65d75168000f241d4522f765315776dae3b14e72fe4f6caeb93477df7f759ca1"
WORKER_STUDY = "kam-census-texas-partition-native-worker-v1"
TAPE_STUDY = "kam-census-texas-partition-native-tape-v1"
PRIOR_GRADE = "eac052e2a9c163e485db495f7e28dbf9359e3044debeedb9096dd241d426c9f5"
PRIOR_JOB, PRIOR_ARRAY = "54273371", "54272270"
PRIOR_GRADE_STAGE = "2109f06eec7a046bf7f44e2480688935bceb20f0704c50ec1df920571dd236eb"
PRIOR_NATIVE_STAGE = "45646fe62638078444d519113c95a4b24a8dc6be7afc5a8f024e8aac285f0b0d"
NATIVE_STAGE = "968126aba767baed709796f9d35b0ae61f0cca01c636e184720404badc1fb880"
DEPENDENCIES = (
    (previous, "b19d04d2417d966ba35a071d3850152d1559f739374492ac2746023b86c46c4e"),
    (prior_analysis, "41067473ba0ee39b6020e310505a0ce1bf1a79f28376adb979310911735ccb31"),
    (prior_check, "98dbbcdf1c83ccfc921fe626f263acd2e94e47469cd6c29d5737def22e6b7ece"),
)
require = analysis.require


def manifest(path, pinned):
    header = previous.bounded_bytes(path, pinned, 65536, private=False).decode("ascii")
    rows = [row.split("  ", 1) for row in header.splitlines()]
    require(bool(rows) and all(len(row) == 2 and prior_check.HEX.fullmatch(row[0]) and Path(row[1]).name == row[1]
                                for row in rows), "strict projected source manifest required")
    pins = {name: pin for pin, name in rows}
    require(len(pins) == len(rows), "duplicate manifest entry")
    root = path.resolve().parent
    for name, pin in pins.items():
        previous.bounded_bytes(root/name, pin, 1 << 20, private=False)
    return root, pins


def admit_stage(args):
    require(previous.owned(args.out.parent) and not os.path.lexists(args.out) and prior_check.JOB.fullmatch(args.grade_job)
            and args.out.name == f"partition-grade-{args.grade_job}.safe.json" and prior_check.JOB.fullmatch(args.array_job)
            and args.array_job not in (PRIOR_ARRAY, PRIOR_JOB, args.grade_job), "invalid fresh CPU grade identity")
    root, pins = manifest(args.grade_stage_manifest, args.grade_stage_sha256)
    for module in (__file__, analysis.__file__, check.__file__):
        path = Path(module).resolve()
        require(path.parent == root and pins.get(path.name) == previous.file_pin(path), "owner process is outside its manifested grade")
    native_root, sources = manifest(args.native_stage_manifest, args.native_stage_sha256)
    require(args.native_stage_sha256 == NATIVE_STAGE and args.protocol.resolve() == native_root/"PROSPECT.md"
            and sources.get("PROSPECT.md") == PROTOCOL
            and args.worker_root.resolve().parent == native_root and args.worker_root.name == "results"
            and previous.owned(args.worker_root), "native root does not bind the approved partition study")
    require(all(previous.file_pin(Path(mod.__file__)) == digest for mod, digest in DEPENDENCIES),
            "the exact prior independent owner dependencies changed")


def prior_grade(args, native, cases):
    parent = previous.read_json(args.prior_grade, PRIOR_GRADE, 2*1024**2)
    require(parent["study"] == previous.STUDY and parent["grade_job"] == PRIOR_JOB
            and parent["native_array_job"] == PRIOR_ARRAY and parent["native_account"] == "joel.harley"
            and parent["native_stage_sha256"] == PRIOR_NATIVE_STAGE == previous.NATIVE_STAGE
            and parent["grade_stage_sha256"] == PRIOR_GRADE_STAGE and parent["protocol_sha256"] == previous.PROTOCOL
            and parent["source_issuance_sha256"] == previous.SOURCE_ISSUANCE and parent["source_wire_sha256"] == previous.SOURCE_WIRE
            and parent["owner_orientation_sha256"] == previous.SOURCE_OWNER
            and parent["confirmation_opened"] is parent["individual_records_exported"] is False
            and parent["all_native_shards_authenticated_before_labels"] is True,
            "the safe reference is not the exact completed prior crossed owner grade")
    published = parent["native_workers"]
    require(type(published) is list and len(published) == 3 and [row["shard_index"] for row in published] == [0, 1, 2],
            "prior grade omitted a completed blind native shard")
    prior_args = SimpleNamespace(array_job=PRIOR_ARRAY, worker_account=parent["native_account"],
                                 worker_root=args.prior_worker_root, native_stage_sha256=PRIOR_NATIVE_STAGE,
                                 grade_job=args.grade_job, worker=[(str(row["shard_index"]), row["raw_job_id"], row["worker_receipt_sha256"])
                                                                  for row in published])
    records, digests = previous.authenticate_before_labels(prior_args, native, cases)
    require(digests == published, "independently checked prior native worker/tape receipts differ from the published grade")
    return parent, records


def admit_shard(args, native, index, raw, safe_pin, cases, prior_receipt, old):
    directory = args.worker_root/f"partition-{args.array_job}-{index}"
    require(previous.owned(directory), "the exact new protected partition worker result directory is required")
    _, widths = prior_check.support(cases)
    expected = {
        "phase": "blind_partition", "job_id": raw, "array_job_id": args.array_job, "shard_index": index,
        "families": 8, "views": 288, "target_edges": 288, "layers": [8, 16], "option_token_ids": list(prior_analysis.CHOICES),
        "protocol_sha256": PROTOCOL, "stage_sha256": args.native_stage_sha256,
        "source_issuance_sha256": previous.SOURCE_ISSUANCE, "source_wire_sha256": previous.SOURCE_WIRE,
        "native_helper_sha256": previous.NATIVE_HELPER, "precision": native.REFERENCE_PRECISION,
        "model_receipt_sha256": native.MODEL_RECEIPT, "tokenizer_sha256": native.TOKENIZER_PIN,
        "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN, "native_forward_count": check.CORE_FORWARDS+check.SUPPORT_FORWARDS,
        "head_reprojection_count": check.HEAD_REPLAYS, "support_widths": widths,
        "owner_orientation_opened": False, "confirmation_opened": False, "hidden_states_serialized": False,
        "prior_native_array_job": PRIOR_ARRAY, "prior_worker_receipt_sha256": prior_receipt["worker_receipt_sha256"],
        "prior_score_tape_sha256": prior_receipt["worker_tape_sha256"], "prior_grade_sha256": PRIOR_GRADE,
    }
    receipt = previous.read_json(directory/"partition-worker.safe.json", safe_pin, 16384)
    require(previous.equal_header(receipt, expected, ("study", "score_tape_sha256", "fidelity"))
            and receipt["study"] == WORKER_STUDY and type(receipt["score_tape_sha256"]) is str
            and prior_check.HEX.fullmatch(receipt["score_tape_sha256"])
            and prior_check.exact(receipt["fidelity"], {*check.FIDELITY, *check.ZERO_KEYS})
            and all(type(value) is int for value in receipt["fidelity"].values()), "new partition worker custody header changed")
    tape_pin = receipt["score_tape_sha256"]
    tape = previous.read_json(directory/"partition-tape.private.json", tape_pin, 32*1024**2)
    require(previous.equal_header(tape, expected | {"fidelity": receipt["fidelity"]}, ("study", "records"))
            and tape["study"] == TAPE_STUDY and all(type(value) is int for value in tape["fidelity"].values()),
            "new private tape does not match the signed partition receipt")
    cells, fidelity = check.verify_records(cases, tape["records"], old)
    require(fidelity == receipt["fidelity"], "worker-level parity counters do not match independent edge accounting")
    return cells, {"shard_index": index, "raw_job_id": raw, "worker_receipt_sha256": safe_pin, "worker_tape_sha256": tape_pin,
                   "native_forward_count": expected["native_forward_count"], "head_reprojection_count": check.HEAD_REPLAYS,
                   "fidelity": fidelity, "prior_worker_receipt_sha256": prior_receipt["worker_receipt_sha256"],
                   "prior_score_tape_sha256": prior_receipt["worker_tape_sha256"]}


def authenticate_before_labels(args, native, cases, parent, earlier):
    receipts = previous.selected_workers(args)
    old_raw = {row["raw_job_id"] for row in parent["native_workers"]}
    require(not old_raw & {worker[0] for worker in receipts.values()} and args.grade_job not in old_raw,
            "old raw tasks are not new partition execution receipts")
    previous.check_slurm(args, receipts)
    shards = prior_check.split_cases(cases)
    admitted, native_jobs = {}, []
    for index in check.SHARDS:
        raw, pin = receipts[index]
        verified, job = admit_shard(args, native, index, raw, pin, shards[index], parent["native_workers"][index], earlier)
        require(not admitted.keys() & verified.keys(), "duplicate county across new native partitions")
        admitted.update(verified)
        native_jobs.append(job)
    require(admitted.keys() == {case.id for case in cases} and sum(job["native_forward_count"] for job in native_jobs) == 15600,
            "owner label opening requires all 864 target-changing pairs and complete prior anchors")
    return admitted, native_jobs


def run(args):
    import grade_residual as earlier_typed
    import wire_contract as legacy_wire

    admit_stage(args)
    require(previous.file_pin(Path(earlier_typed.__file__)) == previous.ORIGINAL_GRADE
            and previous.file_pin(Path(legacy_wire.__file__)) == previous.ORIGINAL_WIRE
            and previous.file_pin(Path(earlier_typed.typed.__file__)) == earlier_typed.TYPED_SHA
            and previous.file_pin(Path(earlier_typed.source_renderer.__file__)) == earlier_typed.RENDERER_SHA
            and previous.file_pin(args.native_helper) == previous.NATIVE_HELPER, "registered native readout/typed orientation helpers changed")
    native = earlier_typed.worker.load_native(args.native_helper)
    cases, ids = previous.admit_source(args, legacy_wire)
    parent, old = prior_grade(args, native, cases)
    current, jobs = authenticate_before_labels(args, native, cases, parent, old)
    labels = previous.owner_labels(args, cases, ids, earlier_typed)
    report = {
        "study": analysis.STUDY, "grade_job": args.grade_job, "native_array_job": args.array_job, "native_account": args.worker_account,
        "native_stage_sha256": args.native_stage_sha256, "grade_stage_sha256": args.grade_stage_sha256, "protocol_sha256": PROTOCOL,
        "source_job": previous.SOURCE_JOB, "source_issuance_sha256": previous.SOURCE_ISSUANCE, "source_wire_sha256": previous.SOURCE_WIRE,
        "owner_orientation_sha256": previous.SOURCE_OWNER, "prior_native_array_job": PRIOR_ARRAY, "prior_grade_sha256": PRIOR_GRADE,
        "native_workers": jobs, "model_receipt_sha256": native.MODEL_RECEIPT, "tokenizer_sha256": native.TOKENIZER_PIN,
        "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN, "precision": native.REFERENCE_PRECISION,
        "core_native_forward_count": 15552, "support_native_forward_count": 48, "head_reprojection_count": 12,
        "all_current_and_prior_shards_authenticated_before_labels": True,
        "confirmation_opened": False, "individual_records_exported": False,
        "analysis": analysis.summarize(cases, current, old, labels, parent["analysis"]),
    }
    return native.write_once(args.out, report)


def main():
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    for name in ("protocol", "grade-stage-manifest", "native-stage-manifest", "issuance", "wire", "orientation", "model-root",
                 "native-helper", "worker-root", "prior-grade", "prior-worker-root", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    for name in ("grade-stage-sha256", "native-stage-sha256", "array-job"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--worker-account", choices=previous.ACCOUNTS, required=True)
    p.add_argument("--worker", nargs=3, action="append", required=True, metavar=("INDEX", "RAW_JOB", "SAFE_SHA256"))
    args = p.parse_args()
    args.grade_job = os.environ.get("SLURM_JOB_ID", "")
    try:
        require(os.environ.get("SLURM_JOB_PARTITION") == "hpg-default" and os.environ.get("SLURM_JOB_ACCOUNT") == "uf-dsi"
                and not os.environ.get("SLURM_JOB_GPUS"), "independent owner CPU-only execution required")
        fingerprint = run(args)
    except (ValueError, OSError, KeyError, TypeError, IndexError, UnicodeError, subprocess.SubprocessError, ImportError) as error:
        raise SystemExit(f"Texas partition owner grade stopped ({type(error).__name__}).") from None
    print(fingerprint, args.out.name)


if __name__ == "__main__":
    main()
