"""Authenticate the exact six independent jobs and release only the fixed NQ aggregate."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat
import subprocess

import numpy as np

import grade_evidence_specific as measured
import scoring_role as custody


STUDY = "kam-nq-nuisance-weight-dose-owner-grade-v1"
JOBS = "kam-nq-nuisance-weight-dose-evaluation-jobs-v1"
WORKER = "kam-nq-nuisance-weight-dose-evaluation-v1"
TAPE = "kam-nq-nuisance-weight-dose-scores-private-v1"
SCORE_MANIFEST = "8a78fa07cc83539a95ba44f55c788a282e961d9f981951c25f63b5c43ecc4118"
ROLE_SOURCE = "79c222c998f0485bfee03d6535fbe46fae7ccfcce5c33c360ec0204b9319c3ae"
PURE = "8005b603a01cf6ad91d1024751984dfe92ac4b1249f74716c93cb4e4a6cfb094"
FIT_AUTHORITY = "e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477"
FIT_TRAIN = "adde190e5f8705324d177dff4989c542899ac4e980d7c6508f773fdb4cb0479b"
FIT_ARCHIVE = "baf87f157725def78043a88f993e9ab96c8d9b68ecf4980027ba60116c2a85bf"
MODEL = "d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab"
PHYSICS_PROTOCOL = "31a6e65975ca3ece18e5956b045c0b46609ac2ce3a3fa575c4f7f275949244c6"
DIRECTION_REGISTRY = "151184e269521547b2cffdc754e1172806005cc8966929fa10c5e35910ccb695"
DIRECTION_PROTOCOL = "848f93e4dd379681370f3d22da811d8e22a78a424e94e711df58ff09a1418369"
EDITS = tuple(f"{direction}-{sign}" for direction in measured.DIRECTIONS for sign in measured.SIGNS)
GRADE_MEMBERS = {"grade_owner.py", "grade_evidence_specific.py", "fixture_grade_evidence_specific.py", "fixture_grade_owner.py",
                 "grade_owner.sbatch"}
SCORE_MEMBERS = {"scoring_role.py", "score_weight_dose.py", "fixture_weight_dose_score.py", "EVALUATION_PROSPECT.md"}
REQUIRED_CHECKS = {"stock_parity_views": 6, "issued_weight_views": 432, "untouched_views": 72, "native_b1_count": 582,
                   "stock_up_output_and_vocab_exact": True, "frozen_model_and_routed_operands_exact": True}
require = custody.require


def public_bytes(path, expected, *, limit=2*1024**2):
    require(custody.pin(expected), "independent source digest required")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit, "invalid pinned source file")
        raw = stream.read(limit+1)
    require(info.st_size == len(raw) and sha256(raw).hexdigest() == expected, "pinned code or archival authority differs")
    return raw


def verify_manifest(path, expected, files):
    root = path.parent
    custody.private_directory(root)
    entries = [line.split("  ") for line in public_bytes(path, expected).decode("ascii").splitlines()]
    result = {name: digest for digest, name in entries}
    require(len(entries) == len(result) and set(result) == files, "the fixed grade or scorer source manifest changed")
    for name, digest in result.items():
        public_bytes(root/name, digest)
    return result


def authorize_registry(value):
    digests = {"score_stage_sha256", "materialization_sha256", "source_release_sha256", "target_packet_sha256"}
    require(custody.exact(value, {"study", "jobs", *digests}) and value["study"] == JOBS
            and value["score_stage_sha256"] == SCORE_MANIFEST and all(custody.pin(value[name]) for name in digests)
            and type(value["jobs"]) is list and len(value["jobs"]) == len(custody.SLOTS),
            "a complete independently pinned six-job evaluation registry is required")
    jobs = value["jobs"]
    require(all(custody.exact(job, {"seed", "route", "job_id", "account", "execution_sha256", "tape_sha256"})
                and type(job["seed"]) is int and job["account"] in custody.ACCOUNTS
                and type(job["job_id"]) is str and custody.JOB.fullmatch(job["job_id"])
                and custody.pin(job["execution_sha256"]) and custody.pin(job["tape_sha256"]) for job in jobs)
            and [(job["seed"], job["route"]) for job in jobs] == list(custody.SLOTS)
            and all(len({job[name] for job in jobs}) == len(jobs) for name in ("job_id", "execution_sha256", "tape_sha256")),
            "one registered seed, route, raw job or sealed output is missing or repeated")
    return jobs


def completed_gpu_jobs(jobs, grade_job):
    expected = {item["job_id"]: item["account"] for item in jobs}
    fields = "JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"
    summary = subprocess.check_output(["sacct", "-nPX", "-j", ",".join(expected), "-o", fields], text=True)
    return admit_scheduler(summary, expected, grade_job)


def admit_scheduler(summary, expected, grade_job):
    seen = {}
    for line in summary.splitlines():
        job, state, code, account, partition, resources = line.split("|")
        require(job not in seen and job != grade_job and state == "COMPLETED" and code == "0:0"
                and partition == "hpg-rtx6000" and "gres/gpu=1" in resources.split(","),
                "an evaluation scheduler allocation is absent, incomplete or incompatible")
        seen[job] = account
    require(seen == expected and len(seen) == len(custody.SLOTS), "evaluation scheduler identity and account changed")
    return seen


def authority_bindings(fit_path, physics_path):
    fit = json.loads(public_bytes(fit_path, FIT_AUTHORITY), object_pairs_hook=custody.unique)
    require(fit["training_sha256"] == FIT_TRAIN and fit["archive_sha256"] == FIT_ARCHIVE
            and set(fit["fits"]) == set(map(str, measured.SEEDS)), "the common archived fitting authority differs")
    checkpoints = {seed: fit["fits"][str(seed)]["top4-silu"]["checkpoints"]["256"] for seed in measured.SEEDS}
    require(all(custody.pin(pin) for pin in checkpoints.values()), "archived checkpoint identity is incomplete")
    physics = custody.read_json(physics_path, custody.PHYSICS)
    expected = {"study": "kam-nq-evidence-specific-weight-geometry-v1", "job_id": "54273233",
                "physics_protocol_sha256": PHYSICS_PROTOCOL, "direction_registry_sha256": DIRECTION_REGISTRY,
                "direction_protocol_sha256": DIRECTION_PROTOCOL, "selected_frobenius_radius": 0.05,
                "physics_admitted": True, "private_issued_weight_sha256": custody.WEIGHT_TAPE,
                "score_or_prompt_opened": False, "model_forward_run": False, "independent_holdout_opened": False}
    names = {f"{seed}-{route}" for seed, route in custody.SLOTS}
    require(all(physics.get(key) == val for key, val in expected.items())
            and custody.exact(physics["six_conditions"], names)
            and custody.exact(physics["exact_attempt_diagnostics"], {"0.05"})
            and physics["exact_attempt_diagnostics"]["0.05"]["failed_conditions"] == {}
            and custody.exact(physics["exact_attempt_diagnostics"]["0.05"]["passed_conditions"], names),
            "common source-blind represented physical seal does not match the authorized score")
    return checkpoints, physics


def safe_expected(registry, release, prior):
    material_fields = ("wire_sha256","ranges_sha256","owner_orientation_sha256","target_packet_sha256")
    return {"study": WORKER, "phase": "evaluation", "stage_sha256": registry["score_stage_sha256"],
            "protocol_sha256": custody.PROTOCOL, "physics_receipt_sha256": custody.PHYSICS,
            "weight_tape_sha256": custody.WEIGHT_TAPE, "materialization_sha256": registry["materialization_sha256"],
            **{field:release[field] for field in material_fields}, "source_release_sha256":registry["source_release_sha256"],
            "engineering_receipt_sha256": prior, "articles":24, "articles_by_width":dict.fromkeys(custody.BANDS,12),
            "views":list(custody.VIEWS), "edits":list(EDITS), "native_precision":custody.NATIVE_PRECISION,
            "archived_weight_selected_radius":0.05, "model_receipt_sha256":MODEL, "tokenizer_sha256":custody.TOKENIZER,
            "tokenizer_config_sha256":custody.TOKENIZER_CONFIG, "owner_orientation_opened":False,
            "independent_holdout_opened":False, "individual_scores_exported":False, "scores_serialized":True}


def safe_worker(job, receipt, expected, checkpoints, physics):
    key = f"{job['seed']}-{job['route']}"
    identity = {name:job[name] for name in ("job_id", "seed", "route", "account")}
    authority = physics["six_conditions"][key]
    physics_case = physics["exact_attempt_diagnostics"]["0.05"]["passed_conditions"][key]
    related = expected | identity | {"old_checkpoint_sha256":checkpoints[job["seed"]],
                                    "stock_weight_sha256":authority["stock_weight_sha256"], "tape_sha256":job["tape_sha256"]}
    require(custody.exact(receipt, related.keys() | {"physical_replay","technical"})
            and all(receipt[name] == value for name, value in related.items())
            and custody.pin(receipt["stock_weight_sha256"]), "score safe receipt differs from old archive, source or physics authority")
    technical = receipt["technical"]
    extra = {"stock_vocab_words_aggregate_sha256", "canary_prompt_widths"}
    require(custody.exact(technical, REQUIRED_CHECKS.keys() | extra)
            and all(type(technical[key]) is type(value) and technical[key] == value for key, value in REQUIRED_CHECKS.items())
            and custody.pin(technical["stock_vocab_words_aggregate_sha256"]),
            "registered exact native B1 fidelity or call counts did not pass")
    widths = technical["canary_prompt_widths"]
    require(type(widths) is list and len(widths) == 2 and all(type(width) is int for width in widths)
            and 2048 < widths[0] <= 4096 < widths[1] <= 8128, "native stock controls do not cover both width bands")
    physical = receipt["physical_replay"]
    require(custody.exact(physical, EDITS), "the six physical replay commitments are incomplete")
    for name in EDITS:
        words = physical[name]
        assay = physics_case["by_signed_ray"][name]
        require(custody.exact(words, {"frobenius","weight_sha256"}) and custody.pin(words["weight_sha256"])
                and type(words["frobenius"]) is float and math.isfinite(words["frobenius"])
                and abs(words["frobenius"]-assay["frobenius"]) <= 1e-12 and 0.0475 <= words["frobenius"] <= 0.0525,
                "one scored BF16 edit did not replay its common physical dose")
    require(len({value["weight_sha256"] for value in physical.values()}) == len(EDITS),
            "two scored matrices collapsed to one represented weight")
    return widths


def sealed_workers(root, jobs, expected, checkpoints, physics):
    receipts, paths = [], []
    custody.private_directory(root)
    for job in jobs:
        directory = root/f"evaluation-{job['seed']}-{job['route']}-{job['job_id']}"
        custody.private_directory(directory)
        require({file.name for file in directory.iterdir()} == {"execution.safe.json", "scores.private.json"},
                "one sealed score worker output is incomplete or unexpectedly broad")
        receipt = custody.read_json(directory/"execution.safe.json", job["execution_sha256"], limit=128*1024)
        safe_worker(job, receipt, expected, checkpoints, physics)
        receipts.append(receipt)
        paths.append(directory/"scores.private.json")
    # All safe metadata and tape bytes are authenticated before any scalar tape is decoded.
    tapes = [custody.read_sealed(path, job["tape_sha256"], limit=2*1024**2)
             for job, path in zip(jobs,paths,strict=True)]
    return receipts, tapes


def triplet(value):
    require(type(value) is list and len(value) == 3 and all(
        type(x) is float and math.isfinite(x) and x >= 0. for x in value), "a native finite NLL triplet is missing")
    return value


def scalar_blocks(receipts, tapes):
    values = []
    for receipt, encoded in zip(receipts, tapes, strict=True):
        tape = json.loads(encoded, object_pairs_hook=custody.unique)
        binding = {key: value for key, value in receipt.items() if key not in ("study", "tape_sha256")}
        require(custody.exact(tape, binding.keys() | {"study","records"}) and tape["study"] == TAPE
                and all(tape[k] == v for k, v in binding.items())
                and type(tape["records"]) is list and len(tape["records"]) == 24,
                "an authenticated tape does not reproduce its native frame or complete articles")
        ids, bands, stock, edits, untouched, kl = [], [], [], [], [], []
        for row in tape["records"]:
            require(custody.exact(row, {"id","width_band","stock","untouched","edits"}) and custody.pin(row["id"])
                    and row["width_band"] in custody.BANDS and custody.exact(row["edits"], EDITS),
                    "the private tape lost its exact result fields, views or opaque join handle")
            ids.append(row["id"])
            bands.append(row["width_band"])
            stock.append(triplet(row["stock"]))
            untouched.append(triplet(row["untouched"]))
            edit_scores, kl_scores = [], []
            for name in EDITS:
                entry = row["edits"][name]
                require(custody.exact(entry, {"nll","removed_kl"}) and type(entry["removed_kl"]) is float
                        and math.isfinite(entry["removed_kl"]) and entry["removed_kl"] >= 0.,
                        "a signed edit lacks its exact finite stock-to-edit KL")
                edit_scores.append(triplet(entry["nll"]))
                kl_scores.append(entry["removed_kl"])
            edits.append(edit_scores)
            kl.append(kl_scores)
        require(len(set(ids)) == 24 and Counter(bands) == {"2k-4k":12,"4k-8k":12},
                "duplicate articles or incomplete registered width bands")
        values.append((tuple(zip(ids,bands,strict=True)), np.array(stock), np.array(edits), np.array(untouched), np.array(kl)))
    common = values[0][0]
    require(all(value[0] == common for value in values), "the six workers disagree on opaque article order or widths")
    untouched = values[0][3]
    words = untouched.view(np.uint64)
    require(all(np.array_equal(value[3].view(np.uint64), words) for value in values),
            "same native untouched-LLM NLL words disagree across workers; stop for technical investigation")
    stock = np.stack([value[1] for value in values],axis=1).reshape(24,3,2,3)
    edited = np.stack([value[2] for value in values],axis=1).reshape(24,3,2,3,2,3)
    kl = np.stack([value[4] for value in values],axis=1).reshape(24,3,2,3,2)
    return common, stock, edited, untouched, kl


def verify_owner_source(scope, original, material, material_hash, release, ordered, receipts):
    for path in (scope, original, original/"worker", original/"owner"):
        custody.private_directory(path)
    require(original.name.startswith("materialized-") and not os.path.lexists(scope/"orientation.private.json")
            and not scope.resolve().is_relative_to(original.resolve()), "owner orientation must stay in its separate admitted role")
    original_material = custody.read_json(original/"materialization.safe.json", material_hash)
    require(original_material == material, "the native role materialization has a different owner original")
    pins = custody.admit_materialization(material, "evaluation")
    wire, ranges = (custody.read_json(scope/name, digest) for name, digest in (
        ("tokens.private.json", pins[custody.FILES[0]]), ("ranges.private.json", pins[custody.FILES[1]])))
    targets = custody.read_json(scope/"targets.private.json", release["target_packet_sha256"])
    orientation = custody.read_json(original/"owner/orientation.private.json", pins[custody.FILES[2]])
    verified = custody.prepare_packet(material, material_hash, wire, ranges, orientation)
    require(verified == targets and custody.file_digest(verified) == release["target_packet_sha256"],
            "owner role does not independently derive the identical narrow native target packet")
    rows = wire["rows"]
    expected = tuple((row["id"],row["width_band"]) for row in rows)
    widths = [min(row["prompt_width"] for row in rows), max(row["prompt_width"] for row in rows)]
    require(ordered == expected and all(receipt["technical"]["canary_prompt_widths"] == widths for receipt in receipts),
            "sealed score roster or width extrema differ from the independent materialization")
    return widths


def run(args):
    grade_job = os.getenv("SLURM_JOB_ID","")
    require(custody.JOB.fullmatch(grade_job) and os.getenv("SLURM_JOB_PARTITION") == "hpg-default"
            and os.getenv("SLURM_JOB_ACCOUNT") == "uf-dsi" and not os.getenv("SLURM_JOB_GPUS"),
            "the independent owner grade requires a CPU-only scheduler allocation")
    grade_source = args.grade_manifest.parent.resolve()
    require(Path(__file__).resolve().parent == Path(measured.__file__).resolve().parent == grade_source,
            "the owner reducer and pure analysis must share their registered stage")
    grade_manifest = verify_manifest(args.grade_manifest, args.grade_sha256, GRADE_MEMBERS)
    require(grade_manifest["grade_evidence_specific.py"] == PURE, "the original tested estimators changed")
    score_stage = args.score_stage.resolve()
    winner = verify_manifest(score_stage/"SCORE.sha256", SCORE_MANIFEST, SCORE_MEMBERS)
    require(winner["scoring_role.py"] == ROLE_SOURCE and winner["EVALUATION_PROSPECT.md"] == custody.PROTOCOL,
            "custody logic or frozen prospect has a different native pin")
    public_bytes(Path(custody.__file__), ROLE_SOURCE)
    custody.private_directory(args.out.parent)
    require(not os.path.lexists(args.out) and not args.out.resolve().is_relative_to(score_stage)
            and not args.out.resolve().is_relative_to(args.materialization_root.resolve()),
            "owner result needs a separate fresh destination")
    registry = custody.read_json(args.jobs, args.jobs_sha256, limit=128*1024)
    jobs = authorize_registry(registry)
    completed_gpu_jobs(jobs,grade_job)
    checkpoints, physics = authority_bindings(args.fit_authority,args.physics)
    scope = score_stage/"evaluation-worker"
    custody.private_directory(scope)
    require({file.name for file in scope.iterdir()} == {"source-release.safe.json","materialization.safe.json",
            "targets.private.json","tokens.private.json","ranges.private.json"}, "evaluation worker source scope changed")
    release = custody.read_json(scope/"source-release.safe.json",registry["source_release_sha256"],limit=128*1024)
    material_hash = registry["materialization_sha256"]
    material = custody.read_json(scope/"materialization.safe.json",material_hash,limit=128*1024)
    custody.admit_release(release,"evaluation",material,material_hash)
    require(release["target_packet_sha256"] == registry["target_packet_sha256"] and
            release["engineering_registry"]["engineering_materialization_sha256"] != material_hash,
            "evaluation cannot reuse the previously examined engineering role")
    prior = custody.admit_engineering(release["engineering_registry"], SCORE_MANIFEST, args.engineering_root)
    expected = safe_expected(registry,release,prior)
    receipts,tapes = sealed_workers(score_stage/"results",jobs,expected,checkpoints,physics)
    ordered,stock,edited,untouched,kl = scalar_blocks(receipts,tapes)
    widths = verify_owner_source(scope,args.materialization_root,material,material_hash,release,ordered,receipts)
    analysis = measured.grade(stock,edited,untouched,kl,[item[1] for item in ordered])
    safe = {"study":STUDY, "job_id":grade_job, "grade_stage_sha256":args.grade_sha256,
            "evaluation_jobs_sha256":args.jobs_sha256, "score_stage_sha256":SCORE_MANIFEST,
            "evaluation_protocol_sha256":custody.PROTOCOL, "physics_receipt_sha256":custody.PHYSICS,
            "weight_tape_sha256":custody.WEIGHT_TAPE, "fit_authority_sha256":FIT_AUTHORITY,
            "archive_training_sha256":FIT_TRAIN, "archive_sha256":FIT_ARCHIVE,
            "old_checkpoints_sha256_by_seed":{str(seed):pin for seed,pin in checkpoints.items()},
            "materialization_sha256":material_hash, "source_release_sha256":registry["source_release_sha256"],
            "target_packet_sha256":release["target_packet_sha256"], "wire_sha256":release["wire_sha256"],
            "ranges_sha256":release["ranges_sha256"], "owner_orientation_sha256":release["owner_orientation_sha256"],
            "engineering_receipt_sha256":prior, "worker_jobs": jobs, "native_forward_count_per_job":582,
            "matched_controls_prompt_widths":widths, "untouched_nll_scalar_words_match_all_six":True,
            "all_six_tapes_authenticated_before_owner_orientation":True, "independent_holdout_opened":False,
            "individual_records_exported":False,"analysis":analysis}
    return custody.write_once(args.out,safe)


def main():
    parser = ArgumentParser(__doc__)
    for name in ("jobs","score-stage","engineering-root","materialization-root","physics","fit-authority","grade-manifest","out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("jobs-sha256","grade-sha256"):
        parser.add_argument(f"--{name}", required=True)
    os.umask(0o077)
    try:
        args = parser.parse_args()
        digest = run(args)
    except (OSError,ValueError,KeyError,IndexError,TypeError,subprocess.CalledProcessError) as problem:
        raise SystemExit(f"Independent NQ evaluation grade stopped ({type(problem).__name__}).") from None
    print(digest,args.out.name)


if __name__ == "__main__":
    main()
