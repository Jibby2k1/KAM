"""Authenticate the Georgia native cube, then open and reduce the typed role."""

from argparse import ArgumentParser
import os
from pathlib import Path
import re
import subprocess
from types import FunctionType

import grade_partition as manifests
import grade_propagation as sealed
import grade_residual as typed
import reduce_georgia as analysis
import verify_georgia as verify
import verify_propagation as blind
import wire_contract

PROTOCOL = "c64b47ee2c0bfeb1661c77c1f5b887bbb66ccbdb2e994b4475959485a306ca40"
NATIVE_STAGE = "b0a882b068f508ddbbfc7e490663fa254798b649d164c97ed01add211556ee86"
TRANSPORT_STAGE = "3b72fecba349a1aa2f76cbbbd859e7b0dfeae136ec8ee648d4b132869ee44dd4"
SOURCE_STAGE = "4665ada3c6b110adbd0feaa8a72d22857cc8100d4c1e41b18d1951034fcc1191"
REGISTRATION = "04e45d0ab6fc5184e9147d31f8a8422367fc2022b22cc8cf4fea3ef31c37689b"
ISSUANCE = "d9775fbe38856be4ab4035f4f7f2878ce7645ce1ac42858b991a4d5514bb0a3f"
WIRE = "dcd512116cfc44a25b6369dbc9a0f4f348eb47d1c2aa7f0a2440e72117749dce"
ORIENTATION = "864f6ea60a101bd29c29070867dca8aa0d698ef4327c78887a37237c6a0a4559"
STUDY = "kam-census-georgia-cube-owner-grade-v1"
WORKER_STUDY = "kam-census-georgia-cube-native-worker-v1"
TAPE_STUDY = "kam-census-georgia-cube-native-tape-v1"
require = analysis.require


def admit_stage(args):
    require(sealed.owned(args.out.parent) and not os.path.lexists(args.out)
            and blind.JOB.fullmatch(args.grade_job) and blind.JOB.fullmatch(args.array_job)
            and args.array_job != args.grade_job and args.out.name == f"georgia-cube-grade-{args.grade_job}.safe.json",
            "fresh CPU grade job and output required")
    grade, members = manifests.manifest(args.grade_stage_manifest, args.grade_stage_sha256)
    require(sealed.owned(grade) and set(members) == {
        "grade_georgia.py", "reduce_georgia.py", "verify_georgia.py", "fixture_grade_georgia.py", "grade_georgia.sbatch"
    }, "exact protected Georgia grade package required")
    for source in (__file__, analysis.__file__, verify.__file__):
        path = Path(source).resolve()
        require(path.parent == grade and members[path.name] == sealed.file_pin(path), "running grader outside its source seal")
    worker, pins = manifests.manifest(args.native_stage_manifest, NATIVE_STAGE)
    require(sealed.owned(worker) and pins["PROSPECT.md"] == PROTOCOL and sealed.owned(worker/"results")
            and args.wire == worker/"georgia-worker"/"wire.private.json"
            and args.issuance == worker/"georgia-worker"/"issuance.safe.json"
            and args.orientation == grade/"georgia-owner"/"orientation.private.json",
            "worker and owner roles must be independently staged")
    dependencies = ((typed, sealed.ORIGINAL_GRADE), (wire_contract, sealed.ORIGINAL_WIRE),
                    (typed.typed, typed.TYPED_SHA), (typed.source_renderer, typed.RENDERER_SHA))
    require(all(sealed.file_pin(Path(module.__file__)) == pin for module, pin in dependencies)
            and sealed.file_pin(args.native_helper) == sealed.NATIVE_HELPER, "independent source reader changed")
    return worker/"results"


def admit_source(args):
    source = sealed.read_json(args.issuance, ISSUANCE, 65536)
    require(source["study"] == "kam-georgia-pl2020-cube-source-issuance-v1"
            and source["artifacts"] == {"wire_sha256": WIRE, "orientation_sha256": ORIENTATION}
            and source["source_stage_sha256"] == SOURCE_STAGE and source["registration_sha256"] == REGISTRATION
            and source["protocol_sha256"] == PROTOCOL and source["geometry_pass"] is True
            and source["completed_model_forwards"] == 0, "Georgia independent source commit changed")
    wire = sealed.read_json(args.wire, WIRE, 16*1024**2)
    require(wire["study"] == "kam-georgia-pl2020-cube-blind-wire-v1", "Georgia-only blind wire required")
    cases = blind.wire_cases(wire | {"study": "kam-census-texas-propagation-wire-v1"}, wire_contract)
    return cases, [row["id"] for row in wire["rows"]]


def admit_shard(root, args, native, index, raw, pin, cases):
    directory = root/f"georgia-cube-{args.array_job}-{index}"
    require(sealed.owned(directory), "protected Georgia worker result directory required")
    _, widths = blind.support(cases)
    expected = {
        "phase": "blind_georgia_cube", "job_id": raw, "array_job_id": args.array_job, "shard_index": index,
        "families": 8, "views": 288, "target_edges": 288, "layers": [8, 16], "option_token_ids": list(typed.CHOICES),
        "protocol_sha256": PROTOCOL, "stage_sha256": NATIVE_STAGE, "source_issuance_sha256": ISSUANCE,
        "source_wire_sha256": WIRE, "native_helper_sha256": sealed.NATIVE_HELPER, "precision": native.REFERENCE_PRECISION,
        "model_receipt_sha256": native.MODEL_RECEIPT, "tokenizer_sha256": native.TOKENIZER_PIN,
        "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN, "native_forward_count": 9808,
        "head_reprojection_count": 4, "support_widths": widths, "owner_orientation_opened": False,
        "confirmation_opened": False, "hidden_states_serialized": False, "source_registration_sha256": REGISTRATION,
        "source_stage_sha256": SOURCE_STAGE, "transport_stage_sha256": TRANSPORT_STAGE, "historical_score_tapes_opened": False,
    }
    safe = sealed.read_json(directory/"cube-worker.safe.json", pin, 16384)
    require(sealed.equal_header(safe, expected, ("study", "score_tape_sha256", "fidelity"))
            and safe["study"] == WORKER_STUDY and blind.HEX.fullmatch(safe["score_tape_sha256"])
            and blind.exact(safe["fidelity"], {*verify.FIDELITY, *verify.ZERO_KEYS})
            and all(type(count) is int for count in safe["fidelity"].values()), "native receipt differs from Georgia contract")
    tape = sealed.read_json(directory/"cube-tape.private.json", safe["score_tape_sha256"], 32*1024**2)
    require(sealed.equal_header(tape, expected | {"fidelity": safe["fidelity"]}, ("study", "records"))
            and tape["study"] == TAPE_STUDY and all(type(count) is int for count in tape["fidelity"].values()),
            "native tape differs from its authenticated Georgia receipt")
    cases, counters = verify.verify_records(cases, tape["records"])
    require(counters == safe["fidelity"], "independent blind checks disagree with worker controls")
    return cases, {"shard_index": index, "raw_job_id": raw, "worker_receipt_sha256": pin,
                   "worker_tape_sha256": safe["score_tape_sha256"], "fidelity": counters}


def owner_labels(args, cases, identities):
    raw = sealed.read_json(args.orientation, ORIENTATION, 1024**2)
    roles = typed.source_renderer.texas_roles()
    roles.GEOID = re.compile(r"13[0-9]{9}\Z", re.ASCII)
    roles.COUNTY = re.compile(r"13[0-9]{3}\Z", re.ASCII)
    roles.ROW = re.compile(r"(13[0-9]{9}) \| ([1-9][0-9]*)\Z", re.ASCII)
    _, _, _, numerical = typed.source_renderer.load_dependencies()
    codec = numerical.NumericalCodec(args.model_root)
    original = typed.admit_labels
    grade = FunctionType(original.__code__, original.__globals__ | {
        "OWNER_STUDY": "kam-georgia-pl2020-cube-owner-orientation-v1"
    }, "typed_georgia_owner_projection")
    labels = grade(raw, identities, cases, roles, codec)
    for case in cases:
        for tokens in case.views.values():
            text = codec.user_text(tokens[:-2])
            tail = text.rsplit("\n", 1)[-1]
            match = roles.MENU.fullmatch(tail)
            require(match and match[1] == "C", "the final typed menu row is absent")
            offset = len(text)-len(tail)
            encoded = codec.encode(text)
            number = roles.payload_words(encoded.offsets, (offset+match.start(2), offset+match.end(2)))
            require(tuple(encoded.ids) == tuple(tokens[:-2]) and number[1]-1 == case.late_sites["last_menu_token"],
                    "the independent source re-encoding changed the intervention boundary")
    return labels


def run(args):
    root = admit_stage(args)
    native = typed.worker.load_native(args.native_helper)
    cases, identities = admit_source(args)
    jobs = sealed.selected_workers(args)
    sealed.check_slurm(args, jobs)
    shards = blind.split_cases(cases)
    records, receipts = {}, []
    for index in verify.SHARDS:
        shard, receipt = admit_shard(root, args, native, index, *jobs[index], shards[index])
        require(not records.keys() & shard.keys(), "duplicate native county score")
        records.update(shard)
        receipts.append(receipt)
    require(set(records) == {case.id for case in cases}, "all native county outcomes must authenticate before labels")
    labels = owner_labels(args, cases, identities)
    receipt = {"study": STUDY, "grade_job": args.grade_job, "native_array_job": args.array_job,
               "native_account": args.worker_account, "protocol_sha256": PROTOCOL,
               "native_stage_sha256": NATIVE_STAGE, "grade_stage_sha256": args.grade_stage_sha256,
               "source_stage_sha256": SOURCE_STAGE, "source_issuance_sha256": ISSUANCE, "source_wire_sha256": WIRE,
               "source_registration_sha256": REGISTRATION, "owner_orientation_sha256": ORIENTATION,
               "native_workers": receipts, "model_receipt_sha256": native.MODEL_RECEIPT,
               "tokenizer_sha256": native.TOKENIZER_PIN, "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN,
               "precision": native.REFERENCE_PRECISION, "core_native_forward_count": 29376,
               "support_native_forward_count": 48, "head_reprojection_count": 12,
               "all_native_shards_authenticated_before_labels": True, "historical_score_tapes_opened": False,
               "individual_records_exported": False, "analysis": analysis.summarize(cases, records, labels)}
    return native.write_once(args.out, receipt)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("grade-stage-manifest", "native-stage-manifest", "issuance", "wire", "orientation", "model-root", "native-helper", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("grade-stage-sha256", "array-job"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--worker-account", choices=sealed.ACCOUNTS, required=True)
    parser.add_argument("--worker", nargs=3, action="append", required=True, metavar=("INDEX", "RAW_JOB", "SAFE_SHA256"))
    args = parser.parse_args()
    args.grade_job = os.environ.get("SLURM_JOB_ID", "")
    try:
        require(os.environ.get("SLURM_JOB_PARTITION") == "hpg-default" and os.environ.get("SLURM_JOB_ACCOUNT") == "uf-dsi"
                and not os.environ.get("SLURM_JOB_GPUS"), "independent owner CPU runtime required")
        pin = run(args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError, UnicodeError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Georgia owner grade stopped ({type(error).__name__}).") from None
    print(pin, args.out.name)


if __name__ == "__main__":
    main()
