"""Independent CPU grade for the complete Texas answer-prefix cube."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import grade_partition as partition
import grade_propagation as propagation
import reduce_cube as analysis
import reduce_propagation as earlier
import verify_cube as check
import verify_propagation as blind


PROTOCOL = "84cb06a86b8ba2afd07b76dee548a85d0478dd5484ebbf00d80bd4901235bd2e"
NATIVE_STAGE = "3b72fecba349a1aa2f76cbbbd859e7b0dfeae136ec8ee648d4b132869ee44dd4"
PARTITION_GRADE = "950d4b4e97b5a603d60b39d132e01d8a5f5381dd830a1303390a430b972f3110"
PARTITION_JOB, PARTITION_ARRAY = "54278346", "54278042"
PARTITION_GRADE_STAGE = "7d95bded0e20619c7c911814755a4616f7c0e7f033f8920ae1075a08588eb7e8"
WORKER_STUDY = "kam-census-texas-cube-native-worker-v1"
TAPE_STUDY = "kam-census-texas-cube-native-tape-v1"
RECEIPT_NAME, TAPE_NAME = "cube-worker.safe.json", "cube-tape.private.json"
require = analysis.require


def admit_stage(args):
    require(propagation.owned(args.out.parent) and not os.path.lexists(args.out) and blind.JOB.fullmatch(args.grade_job)
            and args.out.name == f"cube-grade-{args.grade_job}.safe.json" and blind.JOB.fullmatch(args.array_job)
            and args.array_job not in (args.grade_job, partition.PRIOR_ARRAY, partition.PRIOR_JOB, PARTITION_ARRAY, PARTITION_JOB),
            "wrong fresh grade or native array identity")
    root, pins = partition.manifest(args.grade_stage_manifest, args.grade_stage_sha256)
    for module in (__file__, analysis.__file__, check.__file__):
        path = Path(module).resolve()
        require(path.parent == root and pins.get(path.name) == propagation.file_pin(path), "running grader is outside its source seal")
    require(propagation.owned(root), "protected grade stage required")
    native_root, native_pins = partition.manifest(args.native_stage_manifest, args.native_stage_sha256)
    require(args.native_stage_sha256 == NATIVE_STAGE and propagation.owned(native_root) and args.protocol.resolve() == native_root/"PROSPECT.md"
            and native_pins.get("PROSPECT.md") == PROTOCOL and args.worker_root.resolve() == native_root/"results"
            and propagation.owned(args.worker_root), "cube native results and exact protocol require one manifested stage")
    for worker, expected in ((args.propagation_worker_root, partition.PRIOR_NATIVE_STAGE),
                             (args.partition_worker_root, partition.NATIVE_STAGE)):
        require(worker.name == "results" and propagation.owned(worker), "protected exact predecessor results root required")
        partition.manifest(worker.parent/"SOURCE.sha256", expected)
    prior_owner = Path(partition.__file__).resolve().parent
    _, pins = partition.manifest(prior_owner/"SOURCE.sha256", PARTITION_GRADE_STAGE)
    for module in (partition, partition.analysis, partition.check):
        path = Path(module.__file__).resolve()
        require(path.parent == prior_owner and pins.get(path.name) == propagation.file_pin(path), "prior partition modules drifted")
    require(all(propagation.file_pin(Path(module.__file__)) == pin for module, pin in partition.DEPENDENCIES),
            "prior propagation grading modules drifted")


def prior_reports(args, native, cases):
    source_args = SimpleNamespace(prior_grade=args.propagation_grade, prior_worker_root=args.propagation_worker_root,
                                  grade_job=args.grade_job)
    colon_receipt, colon_records = partition.prior_grade(source_args, native, cases)
    split_receipt = propagation.read_json(args.partition_grade, PARTITION_GRADE, 2*1024**2)
    require(split_receipt["study"] == partition.analysis.STUDY and split_receipt["grade_job"] == PARTITION_JOB
            and split_receipt["native_array_job"] == PARTITION_ARRAY and split_receipt["native_account"] == "joel.harley"
            and split_receipt["native_stage_sha256"] == partition.NATIVE_STAGE and split_receipt["protocol_sha256"] == partition.PROTOCOL
            and split_receipt["grade_stage_sha256"] == PARTITION_GRADE_STAGE
            and split_receipt["prior_native_array_job"] == partition.PRIOR_ARRAY and split_receipt["prior_grade_sha256"] == partition.PRIOR_GRADE
            and split_receipt["source_issuance_sha256"] == propagation.SOURCE_ISSUANCE
            and split_receipt["source_wire_sha256"] == propagation.SOURCE_WIRE
            and split_receipt["owner_orientation_sha256"] == propagation.SOURCE_OWNER
            and split_receipt["all_current_and_prior_shards_authenticated_before_labels"] is True
            and split_receipt["confirmation_opened"] is split_receipt["individual_records_exported"] is False,
            "expected the exact completed predecessor partition grade")
    workers = split_receipt["native_workers"]
    require(type(workers) is list and [worker["shard_index"] for worker in workers] == list(check.SHARDS),
            "published partition grade omitted one exact shard")
    split_args = SimpleNamespace(array_job=PARTITION_ARRAY, worker_account=split_receipt["native_account"],
                                 worker_root=args.partition_worker_root, native_stage_sha256=partition.NATIVE_STAGE,
                                 grade_job=args.grade_job, worker=[(str(item["shard_index"]), item["raw_job_id"], item["worker_receipt_sha256"])
                                                                  for item in workers])
    split_records, checked = partition.authenticate_before_labels(split_args, native, cases, colon_receipt, colon_records)
    require(checked == workers, "independent partition predecessor tapes differ from the published digest lineage")
    return colon_receipt, split_receipt, colon_records, split_records


def lineage(propagated, divided):
    keys = ("native_array_job", "worker_receipt_sha256", "score_tape_sha256", "grade_sha256")
    out = {}
    for role, array, grade, worker in (("propagation", partition.PRIOR_ARRAY, partition.PRIOR_GRADE, propagated),
                                       ("partition", PARTITION_ARRAY, PARTITION_GRADE, divided)):
        values = (array, worker["worker_receipt_sha256"], worker["worker_tape_sha256"], grade)
        out.update({f"prior_{role}_{key}": value for key, value in zip(keys, values, strict=True)})
    return out


def metadata(args, native, index, raw, cases, propagated, divided):
    _, support_widths = blind.support(cases)
    return {"phase": "blind_cube", "job_id": raw, "array_job_id": args.array_job, "shard_index": index,
            "families": 8, "views": 288, "target_edges": 288, "layers": [8, 16], "option_token_ids": list(earlier.CHOICES),
            "protocol_sha256": PROTOCOL, "stage_sha256": args.native_stage_sha256,
            "source_issuance_sha256": propagation.SOURCE_ISSUANCE, "source_wire_sha256": propagation.SOURCE_WIRE,
            "native_helper_sha256": propagation.NATIVE_HELPER, "precision": native.REFERENCE_PRECISION,
            "model_receipt_sha256": native.MODEL_RECEIPT, "tokenizer_sha256": native.TOKENIZER_PIN,
            "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN, "native_forward_count": check.CORE_FORWARDS+check.SUPPORT_FORWARDS,
            "head_reprojection_count": check.HEAD_REPLAYS, "support_widths": support_widths, "owner_orientation_opened": False,
            "confirmation_opened": False, "hidden_states_serialized": False, **lineage(propagated, divided)}


def admit_shard(args, native, index, raw, pin, cases, propagated, divided, colon, split):
    directory = args.worker_root/f"cube-{args.array_job}-{index}"
    require(propagation.owned(directory), "protected cube worker result directory expected")
    header = metadata(args, native, index, raw, cases, propagated, divided)
    safe = propagation.read_json(directory/RECEIPT_NAME, pin, 16384)
    require(propagation.equal_header(safe, header, ("study", "score_tape_sha256", "fidelity")) and safe["study"] == WORKER_STUDY
            and type(safe["score_tape_sha256"]) is str and blind.HEX.fullmatch(safe["score_tape_sha256"])
            and blind.exact(safe["fidelity"], {*check.FIDELITY, *check.ZERO_KEYS})
            and all(type(n) is int for n in safe["fidelity"].values()), "cube receipt does not bind exact source, technical and predecessor fields")
    tape = propagation.read_json(directory/TAPE_NAME, safe["score_tape_sha256"], 32*1024**2)
    require(propagation.equal_header(tape, header | {"fidelity": safe["fidelity"]}, ("study", "records"))
            and tape["study"] == TAPE_STUDY and all(type(n) is int for n in tape["fidelity"].values()), "protected cube tape header changed")
    admitted, counters = check.verify_records(cases, tape["records"], colon, split)
    require(counters == safe["fidelity"], "worker fidelity differs from independent cube/zero-dose accounting")
    return admitted, {"shard_index": index, "raw_job_id": raw, "worker_receipt_sha256": pin,
                      "worker_tape_sha256": safe["score_tape_sha256"], "native_forward_count": header["native_forward_count"],
                      "head_reprojection_count": check.HEAD_REPLAYS, "fidelity": counters, **lineage(propagated, divided)}


def authenticate_current(args, native, cases, old_propagation, old_partition, colon, split):
    jobs = propagation.selected_workers(args)
    precursors = {row["raw_job_id"] for report in (old_propagation, old_partition) for row in report["native_workers"]}
    require(not precursors & {raw for raw, _ in jobs.values()} and args.grade_job not in precursors, "predecessor raw tasks cannot be new jobs")
    propagation.check_slurm(args, jobs)
    shards = blind.split_cases(cases)
    result, accepted = {}, []
    for index in check.SHARDS:
        raw, pin = jobs[index]
        records, receipt = admit_shard(args, native, index, raw, pin, shards[index], old_propagation["native_workers"][index],
                                       old_partition["native_workers"][index], colon, split)
        require(not result.keys() & records.keys(), "one county appeared in multiple shards")
        result.update(records)
        accepted.append(receipt)
    require(result.keys() == colon.keys() == split.keys() == {case.id for case in cases}
            and sum(shard["native_forward_count"] for shard in accepted) == 29424, "all three studies must preserve the same complete roster")
    return result, accepted


def run(args):
    import grade_residual as prior_typed
    import wire_contract as source_wire

    admit_stage(args)
    require(propagation.file_pin(Path(prior_typed.__file__)) == propagation.ORIGINAL_GRADE
            and propagation.file_pin(Path(source_wire.__file__)) == propagation.ORIGINAL_WIRE
            and propagation.file_pin(Path(prior_typed.typed.__file__)) == prior_typed.TYPED_SHA
            and propagation.file_pin(Path(prior_typed.source_renderer.__file__)) == prior_typed.RENDERER_SHA
            and propagation.file_pin(args.native_helper) == propagation.NATIVE_HELPER, "original typed scorer or native helper drifted")
    native = prior_typed.worker.load_native(args.native_helper)
    cases, source_ids = propagation.admit_source(args, source_wire)
    old_propagation, old_partition, colon, split = prior_reports(args, native, cases)
    current, accepted = authenticate_current(args, native, cases, old_propagation, old_partition, colon, split)
    labels = propagation.owner_labels(args, cases, source_ids, prior_typed)
    receipt = {"study": analysis.STUDY, "grade_job": args.grade_job, "native_array_job": args.array_job,
               "native_account": args.worker_account, "protocol_sha256": PROTOCOL, "native_stage_sha256": args.native_stage_sha256,
               "grade_stage_sha256": args.grade_stage_sha256, "source_job": propagation.SOURCE_JOB,
               "source_issuance_sha256": propagation.SOURCE_ISSUANCE, "source_wire_sha256": propagation.SOURCE_WIRE,
               "owner_orientation_sha256": propagation.SOURCE_OWNER, "native_workers": accepted,
               "prior_propagation_native_array_job": partition.PRIOR_ARRAY, "prior_partition_native_array_job": PARTITION_ARRAY,
               "prior_propagation_grade_sha256": partition.PRIOR_GRADE, "prior_partition_grade_sha256": PARTITION_GRADE,
               "model_receipt_sha256": native.MODEL_RECEIPT, "tokenizer_sha256": native.TOKENIZER_PIN,
               "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN, "precision": native.REFERENCE_PRECISION,
               "core_native_forward_count": 29376, "support_native_forward_count": 48, "head_reprojection_count": 12,
               "all_current_and_prior_shards_authenticated_before_labels": True,
               "confirmation_opened": False, "individual_records_exported": False,
               "analysis": analysis.summarize(cases, current, colon, labels, old_propagation["analysis"], old_partition["analysis"])}
    return native.write_once(args.out, receipt)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("protocol", "grade-stage-manifest", "native-stage-manifest", "issuance", "wire", "orientation", "model-root",
                 "native-helper", "worker-root", "propagation-grade", "propagation-worker-root", "partition-grade", "partition-worker-root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("grade-stage-sha256", "native-stage-sha256", "array-job"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--worker-account", choices=propagation.ACCOUNTS, required=True)
    parser.add_argument("--worker", nargs=3, action="append", required=True, metavar=("INDEX", "RAW_JOB", "SAFE_SHA256"))
    args = parser.parse_args()
    args.grade_job = os.environ.get("SLURM_JOB_ID", "")
    try:
        require(os.environ.get("SLURM_JOB_PARTITION") == "hpg-default" and os.environ.get("SLURM_JOB_ACCOUNT") == "uf-dsi"
                and not os.environ.get("SLURM_JOB_GPUS"), "independent owner CPU-only execution required")
        fingerprint = run(args)
    except (ValueError, OSError, KeyError, TypeError, IndexError, UnicodeError, subprocess.SubprocessError, ImportError) as error:
        raise SystemExit(f"Texas cube owner grade stopped ({type(error).__name__}).") from None
    print(fingerprint, args.out.name)


if __name__ == "__main__":
    main()
