"""Re-read only the exact previously graded removed-witness role."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from types import SimpleNamespace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import grade_owner as prior_grade
import score_weight_dose as scorer
import scoring_role as custody
from gold_kl import ABSOLUTE, RELATIVE, require, split_forward_kl, tolerance, validate_scalar_decomposition


STUDY = "kam-nq-weight-dose-gold-other-kl-reread-v1"
TAPE = "kam-nq-weight-dose-gold-other-kl-private-v1"
OLD_GRADE = "6389f12c7902534d5826d89a4fa4d76076ca8fc38fbee33ceb296c830bcd8cb0"
OLD_GRADE_JOB = "54279568"
OLD_REGISTRY = "4f2bd9e99e9eb4173c49d23574746ef5a31d705323f4ffb53be61f00ec917118"
OLD_MATERIAL = "77bef89fa19e206998677621a252fd01fb7e07f16dca0ffa7380f47e147c8ebf"
OLD_RELEASE = "46cf9d571e8eb71db58454eeb4d7bac31a2d026faad2691ef8356a65595a76c8"
OLD_TARGETS = "084de7c1cb1ae195f9cf9a7fc0fe38518f0e320270ba806ac8612f52b37697e7"
PROSPECT = "27eb31ac49db7cc8f6a00f1312dd73d27b592b3869510b3697dba424afe93b4e"
OLD_SCORER = "kam_nq_nuisance_weight_dose_native_v1"
OLD_GRADER = "kam_nq_evidence_specific_weight_grade_v1.yamjPyKs"
OLD_GRADE_MANIFEST = "fdc964c5d722d3275412d128fe94ab963bd3eef890d0dbe128eb54e5dc95771d"
PHYSICS_ROOT = "kam_nq_evidence_specific_weight_dose_v1/results/physics-54273233"
FILES = {"PROSPECT.md","gold_kl.py","reread_gold_kl.py","fixture_gold_kl.py","gold_kl_custody.py","reread_gold_kl.sbatch"}


def float_word(value):
    return struct.pack(">d",value)


def assert_nll(value, old):
    require(type(old) is float and math.isfinite(old) and old >= 0.
            and math.isfinite(value) and float_word(value)==float_word(old),
            "the independently archived R-view answer NLL word changed in the native read")


def check_old_kl(value, old):
    require(type(old) is float and math.isfinite(old) and old >= 0.
            and math.isfinite(value) and value >= 0. and abs(value-old) <= tolerance(value,old),
            "the original archived R-view whole-vocabulary KL did not replay")
    return abs(value-old),float_word(value)==float_word(old)


def input_order(rows, old_rows):
    require(type(old_rows) is list and len(rows)==len(old_rows)==24,
            "the re-read must retain every previously graded article")
    for row,old in zip(rows,old_rows,strict=True):
        require(custody.exact(old,{"id","width_band","stock","untouched","edits"}) and
                all(row[key]==old[key] for key in ("id","width_band"))
                and custody.exact(old["edits"],scorer.EDITS),"the archived scalar role and exact ordering changed")
    return zip(rows,old_rows,strict=True)


@torch.no_grad()
def reread(rows, old_rows, archived, issued, model, reader, route, *, device):
    allowed = input_order(rows,old_rows)
    model_frozen=scorer.native_stage.module_version(model)
    archive_frozen=scorer.native_stage.tensor_state(archived)
    weight=archived.up.weight.detach().cpu().bfloat16().contiguous()
    ordered=sorted(rows,key=lambda row:(row["prompt_width"],row["id"]))
    supports={ordered[0]["id"],ordered[-1]["id"]}
    require(len(supports)==2,"distinct fixed shortest and longest R-view articles are required")
    truth=[]
    counts={"native_b1_count":0,"archive_stock_output_word_canaries":0,"archived_nll_words_exact":0,
            "archived_whole_kl_compared":0,"archived_whole_kl_words_exact":0,"answer_token_rows":0}
    max_replay,max_closure=0.,0.
    removed=2
    with scorer.freeze_route(archived,route,device) as adapter:
        frozen=scorer.module_without_up(adapter)
        stock_native=adapter.up
        stock=scorer.SealedUp(weight,device)
        edits={name:scorer.SealedUp(issued[name],device) for name in scorer.EDITS}
        issued_versions={name:scorer.native_stage.module_version(up) for name,up in edits.items()}
        stock_version=scorer.native_stage.module_version(stock)
        for row,reference in allowed:
            prompt=torch.tensor(row["views"]["R"],dtype=torch.long,device=device)
            target=torch.tensor(row["target"],dtype=torch.long,device=device)
            control=row["id"] in supports
            base,physical=scorer.score_with_up(reader,adapter,stock,prompt,target,capture=control)
            untouched=reader(prompt,target)
            stock_nll=float(scorer.archived_score.mean_token_nll(base,target))
            untouched_nll=float(scorer.archived_score.mean_token_nll(untouched,target))
            assert_nll(stock_nll,prior_grade.triplet(reference["stock"])[removed])
            assert_nll(untouched_nll,prior_grade.triplet(reference["untouched"])[removed])
            counts["native_b1_count"]+=2
            counts["archived_nll_words_exact"]+=2
            counts["answer_token_rows"]+=target.numel()
            del untouched
            if control:
                archive_output,archive_word=scorer.score_with_up(reader,adapter,stock_native,prompt,target,capture=True)
                require(scorer.native_stage.same_words(base,archive_output) and
                        scorer.native_stage.same_words(physical,archive_word),"R-only stock archive physical and vocabulary check failed")
                del archive_output,archive_word,physical
                counts["native_b1_count"]+=1
                counts["archive_stock_output_word_canaries"]+=1
            per_edit={}
            archived_replay={}
            stock_other=None
            for name,up in edits.items():
                output,_=scorer.score_with_up(reader,adapter,up,prompt,target)
                old=reference["edits"][name]
                require(custody.exact(old,{"nll","removed_kl"}),"one R-view edit archive did not contain its prior metrics")
                nll=float(scorer.archived_score.mean_token_nll(output,target))
                assert_nll(nll,prior_grade.triplet(old["nll"])[removed])
                old_value=scorer.forward_kl(base,output)
                error,bit_exact=check_old_kl(old_value,old["removed_kl"])
                archived_replay[name]={"nll":nll,"old_implementation_kl":old_value}
                components=split_forward_kl(base,output,target)
                recorded=components.means()
                require(abs(recorded["total_kl"]-old_value)<=tolerance(recorded["total_kl"],old_value),
                        "full new decomposition differs from independently re-executed original KL")
                complement=float(components.stock_other_mass.mean())
                require(math.isfinite(complement) and 0. <= complement <= 1.
                        and (stock_other is None or float_word(stock_other)==float_word(complement)),
                        "unchanged stock gold complement mass differs across edits")
                stock_other=complement
                recorded["old_kl_absolute_error"]=error
                validate_scalar_decomposition(recorded)
                per_edit[name]=recorded
                max_replay=max(max_replay,error)
                max_closure=max(max_closure,recorded["max_token_closure_error"])
                counts["native_b1_count"]+=1
                counts["archived_nll_words_exact"]+=1
                counts["archived_whole_kl_compared"]+=1
                counts["archived_whole_kl_words_exact"]+=int(bit_exact)
            require(scorer.module_without_up(adapter)==frozen and adapter.up is stock_native and
                    scorer.native_stage.module_version(stock)==stock_version and
                    all(scorer.native_stage.module_version(up)==issued_versions[name] for name,up in edits.items()),
                    "a frozen stock or edited live-route matrix was unexpectedly modified")
            truth.append({"id":row["id"],"width_band":row["width_band"],"target_tokens":target.numel(),
                          "stock_other_mass":stock_other,"edits":per_edit,
                          "replay":{"stock_nll":stock_nll,"untouched_nll":untouched_nll,"edits":archived_replay}})
    require(scorer.native_stage.module_version(model)==model_frozen and
            scorer.native_stage.tensor_state(archived)==archive_frozen,"original stock archive changed in the R re-read")
    require(counts["native_b1_count"]==194 and counts["archive_stock_output_word_canaries"]==2
            and counts["archived_nll_words_exact"]==192 and counts["archived_whole_kl_compared"]==144
            and 0<=counts["archived_whole_kl_words_exact"]<=144 and 24<=counts["answer_token_rows"]<=768,
            "R-only exact native re-read lost its registered budget or denominator")
    return truth,counts | {"max_archived_kl_replay_error":max_replay,"max_per_token_chain_closure_error":max_closure,
                            "stock_canary_prompt_widths":[ordered[0]["prompt_width"],ordered[-1]["prompt_width"]],
                            "frozen_words_preserved":True,"only_removed_view_scored":True}


def completed_cpu_baseline():
    reported=subprocess.check_output(["sacct","-nPX","-j",OLD_GRADE_JOB,"-o",
                                      "JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"],text=True)
    rows=[line.split("|") for line in reported.splitlines()]
    require(len(rows)==1 and rows[0][:5]==[OLD_GRADE_JOB,"COMPLETED","0:0","uf-dsi","hpg-default"]
            and "gres/gpu" not in rows[0][5],"the exact independent prior CPU grade is incomplete")


def verify_baseline(args, base, current, native):
    origin,grade=base/OLD_SCORER,base/OLD_GRADER
    for directory in (origin,grade,grade/"authority",grade/"results",origin/"evaluation-worker"):
        custody.private_directory(directory)
    manifest=prior_grade.verify_manifest(grade/"GRADE.sha256",OLD_GRADE_MANIFEST,prior_grade.GRADE_MEMBERS)
    require(manifest["grade_owner.py"]==sha256(Path(prior_grade.__file__).read_bytes()).hexdigest(),
            "the imported prior grade authority was changed")
    grade_safe=custody.read_json(grade/"results"/f"grade-{OLD_GRADE_JOB}.safe.json",OLD_GRADE,limit=128*1024)
    registry=custody.read_json(grade/"authority/evaluation-jobs.safe.json",OLD_REGISTRY,limit=128*1024)
    baseline_jobs=prior_grade.authorize_registry(registry)
    require(grade_safe["study"]==prior_grade.STUDY and grade_safe["job_id"]==OLD_GRADE_JOB
            and grade_safe["evaluation_jobs_sha256"]==OLD_REGISTRY and grade_safe["grade_stage_sha256"]==OLD_GRADE_MANIFEST
            and grade_safe["materialization_sha256"]==registry["materialization_sha256"]==OLD_MATERIAL
            and grade_safe["source_release_sha256"]==registry["source_release_sha256"]==OLD_RELEASE
            and grade_safe["target_packet_sha256"]==registry["target_packet_sha256"]==OLD_TARGETS
            and grade_safe["physics_receipt_sha256"]==custody.PHYSICS
            and grade_safe["weight_tape_sha256"]==custody.WEIGHT_TAPE and grade_safe["worker_jobs"]==baseline_jobs
            and grade_safe["all_six_tapes_authenticated_before_owner_orientation"] is True
            and grade_safe["untouched_nll_scalar_words_match_all_six"] is True
            and grade_safe["independent_holdout_opened"] is grade_safe["individual_records_exported"] is False,
            "the exact previously graded, distinct 24-article role is required")
    completed_cpu_baseline()
    prior_grade.completed_gpu_jobs(baseline_jobs,current)
    previous=next(job for job in baseline_jobs if (job["seed"],job["route"])==(args.seed,args.route))
    path=origin/"results"/f"evaluation-{previous['seed']}-{previous['route']}-{previous['job_id']}"
    custody.private_directory(path)
    require({p.name for p in path.iterdir()}=={"execution.safe.json","scores.private.json"},
            "the matched prior score result does not retain its complete signed tapes")
    source=origin/"evaluation-worker/source-release.safe.json"
    release=custody.read_json(source,OLD_RELEASE,limit=128*1024)
    checkpoints,physics=prior_grade.authority_bindings(args.fit_authority,args.physics)
    expected=prior_grade.safe_expected(registry,release,grade_safe["engineering_receipt_sha256"])
    receipt=custody.read_json(path/"execution.safe.json",previous["execution_sha256"],limit=128*1024)
    prior_grade.safe_worker(previous,receipt,expected,checkpoints,physics)
    raw=custody.read_sealed(path/"scores.private.json",previous["tape_sha256"],limit=2*1024**2)
    tape=json.loads(raw,object_pairs_hook=custody.unique)
    fields={k:v for k,v in receipt.items() if k not in ("study","tape_sha256")}
    require(custody.exact(tape,fields.keys()|{"study","records"}) and tape["study"]==prior_grade.TAPE
            and all(tape[k]==expected for k,expected in fields.items()),
            "the authenticated previous scalar tape differs from its complete exact worker receipt")
    role_args=SimpleNamespace(role="evaluation",engineering_root=origin/"results",materialization_sha256=OLD_MATERIAL,
                              release_sha256=OLD_RELEASE,stage_sha256=prior_grade.SCORE_MANIFEST)
    rows,replayed_release,replayed_engineering=scorer.load_role(role_args,origin)
    require(replayed_release==release and replayed_engineering==grade_safe["engineering_receipt_sha256"]
            and prior_grade.MODEL==native.MODEL_RECEIPT,"old evaluation role or engineering lineage changed")
    return rows,tape["records"],previous,checkpoints[args.seed]


def verify_stage(args):
    root=args.stage_manifest.parent.resolve()
    custody.private_directory(root)
    require(Path(__file__).resolve().parent==root and args.protocol.resolve()==root/"PROSPECT.md"
            and args.protocol_sha256==PROSPECT,"the pinned R-only protocol must share its exact role stage")
    grade_members=prior_grade.verify_manifest(args.stage_manifest,args.stage_sha256,FILES)
    require(grade_members["PROSPECT.md"]==args.protocol_sha256,"the registered R-only prospect changed")
    return root


def run(args):
    job,account=os.getenv("SLURM_JOB_ID",""),os.getenv("SLURM_JOB_ACCOUNT","")
    require(custody.JOB.fullmatch(job) and account in custody.ACCOUNTS and os.getenv("SLURM_JOB_PARTITION")=="hpg-rtx6000",
            "the exact non-Bala RTX allocation is required")
    root=verify_stage(args)
    base=Path("/blue/uf-dsi")/os.environ["USER"]
    origin=base/OLD_SCORER
    verified=SimpleNamespace(stage_manifest=origin/"SCORE.sha256",stage_sha256=prior_grade.SCORE_MANIFEST,
                             protocol=origin/"EVALUATION_PROSPECT.md")
    scorer.verify_stage(verified)
    native=scorer.native_stage.native_helper(args.native_helper)
    custody.private_directory(root/"results")
    out=root/"results"/f"reread-{args.seed}-{args.route}-{job}"
    require(not os.path.lexists(out),"the native R-only read output already exists")
    physics_dir=base/PHYSICS_ROOT
    require(args.physics.resolve()==physics_dir/"execution.safe.json"
            and args.weights.resolve()==physics_dir/"issued-weights.private.pt","exact old protected issuance paths required")
    physics,issued=scorer.load_physics(args)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    require(torch.cuda.is_available() and torch.cuda.device_count()==1
            and native.native_precision(torch)==native.REFERENCE_PRECISION,"archived BF16 RTX runtime required")
    rows,reference,prior,checkpoint=verify_baseline(args,base,job,native)
    model=native.load_reader(native.admit_model(args.model_root))
    archive,old=scorer.archived_score.load_parent(args,native)
    require(old==checkpoint,"the original archived fit is not the graded step-256 fit")
    stock=archive.up.weight.detach().cpu().bfloat16().contiguous()
    dose=scorer.bound_issued(physics,stock,issued,args.seed,args.route)
    read=scorer.archived_score.scoring_function(model,model.model.layers[scorer.native_stage.BLOCK-1],
                                                lambda:torch.autocast("cuda",dtype=torch.bfloat16))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        records,audit=reread(rows,reference,archive,issued,model,read,args.route,device=next(model.parameters()).device)
    require(native.native_precision(torch)==native.REFERENCE_PRECISION,"native precision changed during re-read")
    metadata={"study":STUDY,"phase":"removed_only_post_grade","job_id":job,"account":account,"seed":args.seed,"route":args.route,
              "protocol_sha256":args.protocol_sha256,"stage_sha256":args.stage_sha256,
              "prior_grade_sha256":OLD_GRADE,"prior_jobs_sha256":OLD_REGISTRY,"prior_raw_job_id":prior["job_id"],
              "prior_worker_sha256":prior["execution_sha256"],"prior_tape_sha256":prior["tape_sha256"],
              "materialization_sha256":OLD_MATERIAL,"source_release_sha256":OLD_RELEASE,"target_packet_sha256":OLD_TARGETS,
              "physics_receipt_sha256":custody.PHYSICS,"weight_tape_sha256":custody.WEIGHT_TAPE,
              "archived_checkpoint_sha256":checkpoint,"stock_weight_sha256":scorer.native_stage.tensor_fingerprint(stock),
              "physical_replay":dose,"native_precision":native.REFERENCE_PRECISION,"model_receipt_sha256":native.MODEL_RECEIPT,
              "tokenizer_sha256":native.TOKENIZER_PIN,"tokenizer_config_sha256":native.TOKENIZER_CONFIG_PIN,
              "articles":24,"articles_by_width":dict.fromkeys(custody.BANDS,12),"edits":list(scorer.EDITS),"technical":audit,
              "kl_parity_tolerance":{"absolute":ABSOLUTE,"relative":RELATIVE},
              "individual_records_exported":False,"native_vocabulary_words_serialized":False,
              "owner_orientation_opened":False,"original_reserved_holdout_opened":False}
    from gold_kl_custody import publish
    return publish(out,metadata,records)


def main():
    parser=ArgumentParser(__doc__)
    for name in ("protocol","stage-manifest","physics","weights","native-helper","model-root","fit-work","fit-authority"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    for name in ("protocol-sha256","stage-sha256"):
        parser.add_argument(f"--{name}",required=True)
    parser.add_argument("--seed",type=int,choices=scorer.SEEDS,required=True)
    parser.add_argument("--route",choices=scorer.ROUTES,required=True)
    args=parser.parse_args()
    os.umask(0o077)
    try:
        digest=run(args)
    except (OSError,ValueError,TypeError,KeyError,IndexError,RuntimeError,subprocess.CalledProcessError) as error:
        raise SystemExit(f"NQ R-only native KL re-read stopped ({type(error).__name__}).") from None
    print(digest,"execution.safe.json")


if __name__=="__main__":
    main()
