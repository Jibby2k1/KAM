"""Protected result publication and digest-only authority for the R-only diagnostic."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import grade_owner as prior_grade
import scoring_role as custody


WORKER = "kam-nq-weight-dose-gold-other-kl-reread-v1"
TAPE = "kam-nq-weight-dose-gold-other-kl-private-v1"
REGISTRY = "kam-nq-weight-dose-gold-other-kl-reread-jobs-v1"
BASE_GRADE = "6389f12c7902534d5826d89a4fa4d76076ca8fc38fbee33ceb296c830bcd8cb0"
BASE_REGISTRY = "4f2bd9e99e9eb4173c49d23574746ef5a31d705323f4ffb53be61f00ec917118"
MATERIAL = "77bef89fa19e206998677621a252fd01fb7e07f16dca0ffa7380f47e147c8ebf"
RELEASE = "46cf9d571e8eb71db58454eeb4d7bac31a2d026faad2691ef8356a65595a76c8"
TARGET = "084de7c1cb1ae195f9cf9a7fc0fe38518f0e320270ba806ac8612f52b37697e7"
OLD_SCORE = "kam_nq_nuisance_weight_dose_native_v1"
OLD_GRADE = "kam_nq_evidence_specific_weight_grade_v1.yamjPyKs"
MODEL = "d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab"
EDITS = tuple(f"{name}-{sign}" for name in ("full","protected","sham") for sign in ("plus","minus"))
COMPONENTS = ("total_kl","gold_event_kl","weighted_other_kl","conditional_other_kl")
ERRORS = ("old_kl_absolute_error","max_token_closure_error")
TOLERANCE = {"absolute":1e-12,"relative":1e-10}
NATIVE_COUNTS = {"native_b1_count":194,"archive_stock_output_word_canaries":2,"archived_nll_words_exact":192,
                 "archived_whole_kl_compared":144,"frozen_words_preserved":True,"only_removed_view_scored":True}
require = custody.require


def publish(path, meta, records):
    custody.private_directory(path.parent)
    require(not os.path.lexists(path) and meta["study"]==WORKER and len(records)==24,
            "a complete fresh protected reread result is required")
    with TemporaryDirectory(prefix=".gold-kl-reread-",dir=path.parent) as scratch:
        stage=Path(scratch)/"sealed"
        stage.mkdir(mode=0o700)
        tape_pin=custody.write_once(stage/"kl-components.private.json",meta | {"study":TAPE,"records":records})
        pin=custody.write_once(stage/"execution.safe.json",meta | {"tape_sha256":tape_pin})
        require(not os.path.lexists(path),"the protected reread result appeared during publication")
        os.rename(stage,path)
    return pin


def index_registry(data):
    keys={"study","protocol_sha256","stage_sha256","prior_grade_sha256","prior_jobs_sha256","jobs"}
    require(custody.exact(data,keys) and data["study"]==REGISTRY
            and data["prior_grade_sha256"]==BASE_GRADE and data["prior_jobs_sha256"]==BASE_REGISTRY
            and custody.pin(data["protocol_sha256"]) and custody.pin(data["stage_sha256"])
            and type(data["jobs"]) is list and len(data["jobs"])==6,"all six registered reread jobs are required")
    jobs=data["jobs"]
    require(all(custody.exact(row,{"seed","route","job_id","account","execution_sha256","tape_sha256"})
                and type(row["seed"]) is int and row["account"] in custody.ACCOUNTS and
                type(row["job_id"]) is str and custody.JOB.fullmatch(row["job_id"]) and
                custody.pin(row["execution_sha256"]) and custody.pin(row["tape_sha256"]) for row in jobs)
            and [(row["seed"], row["route"]) for row in jobs]==list(custody.SLOTS)
            and all(len({row[field] for row in jobs})==6 for field in ("job_id","execution_sha256","tape_sha256")),
            "a reread seed route, raw job, safe receipt or tape is duplicated or missing")
    return jobs


def authorize_baseline(base):
    old_grade,old_score=base/OLD_GRADE,base/OLD_SCORE
    for root in (old_grade,old_score,old_grade/"authority",old_grade/"results",old_score/"evaluation-worker"):
        custody.private_directory(root)
    grade=custody.read_json(old_grade/"results/grade-54279568.safe.json",BASE_GRADE,limit=131072)
    registry=custody.read_json(old_grade/"authority/evaluation-jobs.safe.json",BASE_REGISTRY,limit=131072)
    jobs=prior_grade.authorize_registry(registry)
    require(grade["study"]==prior_grade.STUDY and grade["job_id"]=="54279568"
            and grade["materialization_sha256"]==registry["materialization_sha256"]==MATERIAL
            and grade["source_release_sha256"]==registry["source_release_sha256"]==RELEASE
            and grade["target_packet_sha256"]==registry["target_packet_sha256"]==TARGET
            and grade["evaluation_jobs_sha256"]==BASE_REGISTRY and grade["worker_jobs"]==jobs
            and grade["untouched_nll_scalar_words_match_all_six"] is True
            and grade["all_six_tapes_authenticated_before_owner_orientation"] is True
            and grade["independent_holdout_opened"] is grade["individual_records_exported"] is False,
            "exact old graded 24-article role custody failed")
    return grade,jobs,old_score/"evaluation-worker"


def safe_worker(job, old, registry, expected_checkpoint, receipt):
    expected={"study":WORKER,"phase":"removed_only_post_grade","job_id":job["job_id"],"account":job["account"],
              "seed":job["seed"],"route":job["route"],"protocol_sha256":registry["protocol_sha256"],"stage_sha256":registry["stage_sha256"],
              "prior_grade_sha256":BASE_GRADE,"prior_jobs_sha256":BASE_REGISTRY,"prior_raw_job_id":old["job_id"],
              "prior_worker_sha256":old["execution_sha256"],"prior_tape_sha256":old["tape_sha256"],
              "materialization_sha256":MATERIAL,"source_release_sha256":RELEASE,"target_packet_sha256":TARGET,
              "physics_receipt_sha256":custody.PHYSICS,"weight_tape_sha256":custody.WEIGHT_TAPE,
              "archived_checkpoint_sha256":expected_checkpoint,"native_precision":custody.NATIVE_PRECISION,
              "model_receipt_sha256":MODEL,"tokenizer_sha256":custody.TOKENIZER,"tokenizer_config_sha256":custody.TOKENIZER_CONFIG,
              "articles":24,"articles_by_width":dict.fromkeys(custody.BANDS,12),"edits":list(EDITS),
              "kl_parity_tolerance":TOLERANCE,"individual_records_exported":False,"native_vocabulary_words_serialized":False,
              "owner_orientation_opened":False,"original_reserved_holdout_opened":False,"tape_sha256":job["tape_sha256"]}
    require(custody.exact(receipt,expected.keys()|{"stock_weight_sha256","physical_replay","technical"})
            and all(receipt[key]==val for key,val in expected.items()),
            "reread safe receipt failed exact original role, job, runtime or scope custody")
    technical=receipt["technical"]
    require(custody.exact(technical,NATIVE_COUNTS.keys()|{"archived_whole_kl_words_exact","answer_token_rows",
               "max_archived_kl_replay_error","max_per_token_chain_closure_error","stock_canary_prompt_widths"})
            and all(type(technical[key]) is type(val) and technical[key]==val for key,val in NATIVE_COUNTS.items()),
            "lossless technical budget and fidelity controls are required")
    for field,bounds in (("archived_whole_kl_words_exact",(0,144)),("answer_token_rows",(24,768))):
        value=technical[field]
        require(type(value) is int and bounds[0]<=value<=bounds[1],"incorrect R-only technical denominator")
    widths=technical["stock_canary_prompt_widths"]
    require(type(widths) is list and len(widths)==2 and all(type(width) is int for width in widths)
            and 2048<widths[0]<=4096<widths[1]<=8128,"both width bands are required for stock canaries")
    for field in ("max_archived_kl_replay_error","max_per_token_chain_closure_error"):
        require(type(technical[field]) is float and math.isfinite(technical[field]) and technical[field]>=0.,
                "nonfinite error appeared in a technical receipt")


def read_workers(root,jobs,old_jobs,registry,grade,physics):
    custody.private_directory(root)
    safe,tape_paths=[],[]
    for job,old in zip(jobs,old_jobs,strict=True):
        key=f"{job['seed']}-{job['route']}"
        directory=root/f"reread-{key}-{job['job_id']}"
        custody.private_directory(directory)
        require({path.name for path in directory.iterdir()}=={"execution.safe.json","kl-components.private.json"},
                "one matched reread did not produce the two registered protected outputs")
        receipt=custody.read_json(directory/"execution.safe.json",job["execution_sha256"],limit=131072)
        safe_worker(job,old,registry,grade["old_checkpoints_sha256_by_seed"][str(job["seed"])],receipt)
        require(receipt["stock_weight_sha256"]==physics["six_conditions"][key]["stock_weight_sha256"]
                and custody.exact(receipt["physical_replay"],EDIT_NAMES),"reread did not use the original physical weight seal")
        by_ray=physics["exact_attempt_diagnostics"]["0.05"]["passed_conditions"][key]["by_signed_ray"]
        for name in EDITS:
            terms=receipt["physical_replay"][name]
            require(custody.exact(terms,{"weight_sha256","frobenius"}) and custody.pin(terms["weight_sha256"])
                    and type(terms["frobenius"]) is float and math.isfinite(terms["frobenius"])
                    and abs(terms["frobenius"]-by_ray[name]["frobenius"])<=1e-12,
                    "the same immutable applied physical weight dose was not replayed")
        require(len({entry["weight_sha256"] for entry in receipt["physical_replay"].values()})==6,
                "multiple directions collapsed to the same issued weights")
        safe.append(receipt)
        tape_paths.append(directory/"kl-components.private.json")
    tapes=[custody.read_sealed(path,job["tape_sha256"],limit=2*1024**2)
           for path,job in zip(tape_paths,jobs,strict=True)]
    return safe,tapes


EDIT_NAMES = frozenset(EDITS)


def decoded_rows(safe, raw):
    value=json.loads(raw,object_pairs_hook=custody.unique)
    metadata={name:item for name,item in safe.items() if name not in ("study","tape_sha256")}
    require(custody.exact(value,metadata.keys()|{"study","records"}) and value["study"]==TAPE
            and all(value[name]==item for name,item in metadata.items())
            and type(value["records"]) is list and len(value["records"])==24,
            "protected reread tape differs from exact worker seal or enrolled population")
    return value["records"]


def source_roster(scope):
    """Reconfirm only the old narrow packet and committed role geometry, without owner orientation."""
    expected={"source-release.safe.json","materialization.safe.json","tokens.private.json","ranges.private.json","targets.private.json"}
    require({path.name for path in scope.iterdir()}==expected,"the already staged evaluation input scope changed")
    material=custody.read_json(scope/"materialization.safe.json",MATERIAL,limit=131072)
    release=custody.read_json(scope/"source-release.safe.json",RELEASE,limit=131072)
    custody.admit_release(release,"evaluation",material,MATERIAL)
    require(release["target_packet_sha256"]==TARGET,"old stage target packet commitment changed")
    wire=custody.read_json(scope/"tokens.private.json",release["wire_sha256"])
    ranges=custody.read_json(scope/"ranges.private.json",release["ranges_sha256"])
    packet=custody.read_json(scope/"targets.private.json",TARGET)
    validated=custody.assemble_role(material,MATERIAL,wire,ranges,packet)
    return [{"id":row["id"],"width_band":row["width_band"],"target_tokens":len(row["target"]),
             "prompt_width":row["prompt_width"]} for row in validated]
