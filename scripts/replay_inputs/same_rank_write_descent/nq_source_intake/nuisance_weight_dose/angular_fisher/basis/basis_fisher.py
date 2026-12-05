"""Measure the three protected weight secants on the exact old NQ basis role only."""

from argparse import ArgumentParser
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import scoring_role as custody
import score_weight_dose as score

from secant_fisher import DIRECTIONS, EDITS, RADIUS, measure_rays, require, summarize_basis, weight_chords


STUDY = "kam-nq-basis-three-direction-secant-fisher-v1"
BASIS_ROLE = "0fdde284f9b7e8286b1ca9dfbbc7cb0e8362d8b544574fd3bc8306e10792be46"
BASIS_MATERIAL = "5c024611f5c169157d93b3b5ea0fbc522e95d1c585a2a3b2d770e77d1e6c1d90"
BASIS_PROTOCOL = "848f93e4dd379681370f3d22da811d8e22a78a424e94e711df58ff09a1418369"
BASIS_STAGE = "295ae3a4063b58bad2ca7b752076d8ba69bd452183548e9a02cfcd992aa756ea"
DIRECTION_REGISTRY = "151184e269521547b2cffdc754e1172806005cc8966929fa10c5e35910ccb695"
BASIS_STUDY = "kam-nq-evidence-specific-native-basis-v1"
OLD_SCORER = "kam_nq_nuisance_weight_dose_native_v1"
OLD_SCORE = "8a78fa07cc83539a95ba44f55c788a282e961d9f981951c25f63b5c43ecc4118"
OLD_BASIS = "kam_nq_write_learning_materialization_cpu_v1/results/materialized-54266860"
OLD_PHYSICS = "kam_nq_evidence_specific_weight_dose_v1/results/physics-54273233"
DIRECTION_LOGS = "kam_nq_evidence_specific_native_basis_logs_v1"
DIRECTION_ROOT = "kam_nq_evidence_specific_native_basis_results_v1"
NEW_STAGE_PREFIX = "kam_nq_basis_secant_fisher_v1."


def basis_rows(base,native):
    origin=base/OLD_BASIS
    for directory in (origin,origin/"basis"):
        custody.private_directory(directory)
    require(origin.resolve()==origin,"the exact protected 16-article basis source must be an ordinary directory")
    material=custody.read_json(origin/"materialization.safe.json",BASIS_MATERIAL)
    wire=custody.read_json(origin/"basis/tokens.private.json",BASIS_ROLE)
    score.native_learning.admit_materialization(material,wire,"basis",BASIS_ROLE)
    return score.native_learning.rows_for_role(wire,"basis",native.USER_HEADER[0],native.VOCABULARY)


def admit_direction_jobs(base,physics):
    registry_file=base/DIRECTION_LOGS/"directions.safe.json"
    registry=custody.read_json(registry_file,DIRECTION_REGISTRY,limit=131072)
    require(custody.exact(registry,{"study","direction_stage_sha256","jobs"}) and
            registry["study"]=="kam-nq-evidence-specific-direction-jobs-v1" and registry["direction_stage_sha256"]==BASIS_STAGE
            and physics["direction_registry_sha256"]==DIRECTION_REGISTRY and physics["direction_protocol_sha256"]==BASIS_PROTOCOL
            and [(row["seed"],row["route"]) for row in registry["jobs"]]==list(score.SLOTS)
            and len({row["job"] for row in registry["jobs"]})==6,"the exact original six basis directions must authorize this read")
    slots={}
    for slot in registry["jobs"]:
        key=score.slot(slot["seed"],slot["route"])
        old=physics["six_conditions"][key]
        require(custody.exact(slot,{"job","account","seed","route","execution_sha256"}) and
                all(slot[field]==old[field] for field in slot) and custody.JOB.fullmatch(slot["job"]) and
                slot["account"] in custody.ACCOUNTS and custody.pin(slot["execution_sha256"]),
                "the original physical seal binds a different basis-direction job")
        slots[slot["job"]]=slot["account"]
    output=subprocess.check_output(["sacct","-nPX","-j",",".join(slots),"-o",
                                    "JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"], text=True)
    receipts={}
    for row in output.splitlines():
        job,state,code,account,partition,resources=row.split("|")
        require(job not in receipts and state=="COMPLETED" and code=="0:0" and partition=="hpg-rtx6000"
                and "gres/gpu=1" in resources.split(","),"one previous basis direction has incomplete GPU lineage")
        receipts[job]=account
    require(receipts==slots,"the original scheduler roster changed")
    return registry


def bound_directions(base,physics,registry,seed,route,native):
    key=score.slot(seed,route)
    entry=next(row for row in registry["jobs"] if (row["seed"],row["route"])==(seed,route))
    directory=base/DIRECTION_ROOT/f"directions-{key}-{entry['job']}"
    custody.private_directory(directory)
    receipt=custody.read_json(directory/"execution.safe.json",entry["execution_sha256"],limit=131072)
    expected={"study":BASIS_STUDY,"job_id":entry["job"],"seed":seed,"route":route,"protocol_sha256":BASIS_PROTOCOL,
              "basis_articles":16,"basis_role_sha256":BASIS_ROLE,"materialization_sha256":BASIS_MATERIAL,
              "native_precision":native.REFERENCE_PRECISION,"geometry_passed":True,"zero_state_replayed_both_widths":True,
              "archived_backbone_unchanged":True,"development_or_held_opened":False,"removed_covectors_or_case_rows_exported":False}
    pin=physics["six_conditions"][key]["private_direction_tape_sha256"]
    require(all(receipt.get(field)==val for field,val in expected.items()) and receipt["direction_tape_sha256"]==pin
            and custody.pin(receipt["archive_checkpoint_sha256"]),"the original basis direction or archive operand was replaced")
    raw=custody.read_sealed(directory/"unit-directions.private.pt",pin,limit=12*1024**2)
    state=torch.load(BytesIO(raw),weights_only=True,map_location="cpu")
    require(custody.exact(state,DIRECTIONS),"the prior direction tape does not have the full protected angular tuple")
    return receipt,state,entry


@torch.no_grad()
def measure_basis(rows,archive,issued,model,reader,route,*,device,measure=measure_rays):
    require(len(rows)==16 and {row["width_band"] for row in rows}==set(custody.BANDS),
            "the fixed old sixteen basis articles are required")
    order=sorted(rows,key=lambda row:(row["prompt_width"],row["id"]))
    canaries={order[0]["id"],order[-1]["id"]}
    require(len(canaries)==2,"distinct exact short/long basis canaries are required")
    model_fingerprint=score.native_stage.module_version(model)
    archive_states=score.native_stage.tensor_state(archive)
    stock_words=archive.up.weight.detach().cpu().bfloat16().contiguous()
    summaries=[]
    counts={"native_b1_count":0,"stock_exact_canaries":0,"score_words_serialized":False,"only_removed_view_scored":True}
    with score.freeze_route(archive,route,device) as live:
        original=live.up
        stock=score.SealedUp(stock_words,device)
        alternatives={key:score.SealedUp(issued[key],device) for key in EDITS}
        constants=score.module_without_up(live)
        saved_weights={key:score.native_stage.module_version(value) for key,value in alternatives.items()} | {
            "stock":score.native_stage.module_version(stock)}
        for row in rows:
            source=torch.tensor(row["views"]["R"],dtype=torch.long,device=device)
            target=torch.tensor(row["target"],dtype=torch.long,device=device)
            canary=row["id"] in canaries
            reference,physical=score.score_with_up(reader,live,stock,source,target,capture=canary)
            counts["native_b1_count"]+=1
            if canary:
                unedited,native_physical=score.score_with_up(reader,live,original,source,target,capture=True)
                require(score.native_stage.same_words(reference,unedited) and
                        score.native_stage.same_words(physical,native_physical),
                        "explicit BF16 stock did not replay exact removed-view physical and vocabulary words")
                counts["native_b1_count"]+=1
                counts["stock_exact_canaries"]+=1
                del unedited,native_physical,physical
            signed={}
            for name,up in alternatives.items():
                signed[name],_=score.score_with_up(reader,live,up,source,target)
                counts["native_b1_count"]+=1
            summary=measure(reference,signed,forward_kl=score.forward_kl,radius=RADIUS)
            summaries.append((row["width_band"],summary))
            require(score.module_without_up(live)==constants and live.up is original and
                    score.native_stage.module_version(stock)==saved_weights["stock"] and
                    all(score.native_stage.module_version(up)==saved_weights[name] for name,up in alternatives.items()),
                    "a frozen routed native weight or buffer changed during Fisher measurement")
            del signed,reference,source,target
    require(score.native_stage.module_version(model)==model_fingerprint and score.native_stage.tensor_state(archive)==archive_states
            and counts["native_b1_count"]==114 and counts["stock_exact_canaries"]==2,
            "original archive or the exact 114-forward basis budget changed")
    return summarize_basis(summaries,radius=RADIUS),counts | {
        "stock_canary_prompt_widths":[order[0]["prompt_width"],order[-1]["prompt_width"]],"frozen_backbone_and_routed_weights":True}


def verified_stage(args,base):
    root=args.stage_manifest.parent.resolve()
    custody.private_directory(root)
    require(Path(__file__).resolve().parent==root and root.parent==base and root.name.startswith(NEW_STAGE_PREFIX)
            and args.protocol.resolve()==root/"PROSPECT.md","a distinct owner-only prospective basis stage is required")
    members=score.native_stage.pinned(args.stage_manifest,args.stage_sha256).decode("ascii").splitlines()
    entries=[row.split("  ") for row in members]
    accepted={name:pin for pin,name in entries}
    require(len(entries)==len(accepted) and {"PROSPECT.md","basis_fisher.py","secant_fisher.py","fixture_basis_fisher.py"}.issubset(accepted)
            and accepted["PROSPECT.md"]==args.protocol_sha256
            and all(Path(name).name==name and custody.pin(pin) for name,pin in accepted.items()),
            "the authoritative Fisher prospect or readout code is not exactly sealed")
    for name,pin in accepted.items():
        require(not (root/name).is_symlink(),"stage members must be exact ordinary sources")
        score.native_stage.pinned(root/name,pin)
    return root


def run(args):
    job,account=os.getenv("SLURM_JOB_ID",""),os.getenv("SLURM_JOB_ACCOUNT","")
    require(custody.JOB.fullmatch(job) and account in custody.ACCOUNTS and os.getenv("SLURM_JOB_PARTITION")=="hpg-rtx6000",
            "one registered non-Bala RTX allocation is required")
    base=Path("/blue/uf-dsi")/os.environ["USER"]
    root=verified_stage(args,base)
    old=base/OLD_SCORER
    scorer_args=SimpleNamespace(stage_manifest=old/"SCORE.sha256",stage_sha256=OLD_SCORE,protocol=old/"EVALUATION_PROSPECT.md")
    score.verify_stage(scorer_args)
    native=score.native_stage.native_helper(args.native_helper)
    require(args.physics.resolve()==base/OLD_PHYSICS/"execution.safe.json" and
            args.weights.resolve()==base/OLD_PHYSICS/"issued-weights.private.pt","only original common .05 physical issuance is authorized")
    physics,issued=score.load_physics(args)
    registry=admit_direction_jobs(base,physics)
    custody.private_directory(root/"results")
    output=root/"results"/f"basis-fisher-{args.seed}-{args.route}-{job}.safe.json"
    require(not os.path.lexists(output),"existing fit-route Fisher result must remain unchanged")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    require(torch.cuda.is_available() and torch.cuda.device_count()==1 and
            native.native_precision(torch)==native.REFERENCE_PRECISION,"the exact BF16 native reader runtime is required")
    rows=basis_rows(base,native)
    direction,ideals,job_info=bound_directions(base,physics,registry,args.seed,args.route,native)
    model=native.load_reader(native.admit_model(args.model_root))
    archive,checkpoint=score.archived_score.load_parent(args,native)
    require(checkpoint==direction["archive_checkpoint_sha256"],"the secant Fisher originated from a different archived fit")
    stock=archive.up.weight.detach().cpu().bfloat16().contiguous()
    signed_geometry=score.bound_issued(physics,stock,issued,args.seed,args.route)
    matrix_geometry=weight_chords(stock,issued,ideals,radius=RADIUS)
    read=score.archived_score.scoring_function(model,model.model.layers[score.native_stage.BLOCK-1],
                                                lambda:torch.autocast("cuda",dtype=torch.bfloat16))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        comparative,audit=measure_basis(rows,archive,issued,model,read,args.route,device=next(model.parameters()).device)
    require(native.native_precision(torch)==native.REFERENCE_PRECISION,"the reader precision changed during execution")
    result={"study":STUDY,"seed":args.seed,"route":args.route,"job_id":job,"account":account,"articles":16,
            "protocol_sha256":args.protocol_sha256,"stage_sha256":args.stage_sha256,"basis_role_sha256":BASIS_ROLE,
            "basis_materialization_sha256":BASIS_MATERIAL,"basis_direction_job":job_info["job"],
            "basis_direction_receipt_sha256":job_info["execution_sha256"],"basis_direction_tape_sha256":direction["direction_tape_sha256"],
            "native_scorer_source_sha256":OLD_SCORE,"archived_checkpoint_sha256":checkpoint,
            "physics_receipt_sha256":custody.PHYSICS,"issued_weights_sha256":custody.WEIGHT_TAPE,
            "model_receipt_sha256":native.MODEL_RECEIPT,"native_precision":native.REFERENCE_PRECISION,
            "safe_signed_weight_geometry":signed_geometry,"safe_weight_chord_geometry":matrix_geometry,
            "basis_prediction_geometry":comparative,"technical":audit,
            "evaluation_or_holdout_opened":False,"individual_records_exported":False}
    return custody.write_once(output,result),output.name


def main():
    parser=ArgumentParser(__doc__)
    for name in ("protocol","stage-manifest","physics","weights","native-helper","model-root","fit-work","fit-authority"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    for name in ("protocol-sha256","stage-sha256"):
        parser.add_argument(f"--{name}",required=True)
    parser.add_argument("--seed",type=int,choices=score.SEEDS,required=True)
    parser.add_argument("--route",choices=score.ROUTES,required=True)
    os.umask(0o077)
    try:
        value,name=run(parser.parse_args())
    except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError,subprocess.CalledProcessError) as error:
        raise SystemExit(f"NQ original-basis secant Fisher stopped ({type(error).__name__}).") from None
    print(value,name)


if __name__=="__main__":
    main()
