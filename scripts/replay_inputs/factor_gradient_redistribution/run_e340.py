"""Frozen E340 matched fits, generated development scoring and safe reduction."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from importlib import import_module
from math import isfinite
import os
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
import torch

from balance_e340 import ACTIVE, ARMS, CounterAudit, PATHOLOGY, REASONS, agree
from canary_e340 import engine
from reduce_e340 import reduce_architecture
from source_e340 import HERE, LOCK_PIN, ancestors, canonical, file_sha, geometry, need, pinned, plan
from step_e340 import build_generated_tapes, train_step


BASE_PIN = "ef4a2df1c5590e6c4f10a829126b5394e88473cc9d05c4edc5d1a710d2a6653c"
PHYSICAL = "7bac4e01be46203c18af3c15ab47b85464417f2fedad9c63703f734a825d2b6c"
TELEMETRY = "b64b1fa55dae55a3a60a7b2d3e48007267947a54548f7af3cdc9976e742d0cd2"
MANIFEST = "E340_TRAINING_STAGE.sha256"
HEX = re.compile(r"[0-9a-f]{64}\Z")
FRESH_STUDY_KEY = "fresh_E340_generated_only"


def check_manifest(name, sha):
    manifest = HERE / name
    need(type(sha) is str and HEX.fullmatch(sha) and file_sha(manifest)==sha, "E340_manifest_pin_changed")
    members=set()
    for line in manifest.read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        path=HERE/name
        need(name not in members and path.resolve().is_relative_to(HERE) and path.is_file()
             and not path.is_symlink() and HEX.fullmatch(digest) and file_sha(path)==digest,
             "E340_registered_source_bytes_changed")
        members.add(name)
    return members


def read(path, sha):
    need(type(sha) is str and HEX.fullmatch(sha) and path.is_file() and not path.is_symlink(),
         "invalid_pinned_input")
    return pinned(path,sha)


def write(path, value):
    need(path.parent.is_dir() and not path.parent.is_symlink(), "owner_output_parent_unavailable")
    with path.open("xb") as handle:
        os.fchmod(handle.fileno(),0o600)
        handle.write(canonical(value))
        handle.flush()
        os.fsync(handle.fileno())
    return file_sha(path)


def exact_cell_order(lock):
    return tuple((seed,arch,arm) for seed in lock["seeds"] for arch in lock["architectures"] for arm in lock["arms"])


def counters_match(record, updates, arm):
    reasons=record["decisions_at_each_live_state"]
    uses=record["actual_update_uses"]
    return (record["eligible_audited_steps"]==updates and set(reasons)==set(REASONS) and
            set(uses)=={"exact_native_aux_step","changed_aux_step"} and
            all(type(x) is int and x>=0 for x in list(reasons.values())+list(uses.values())) and
            sum(reasons.values())==sum(uses.values())==updates and
            uses["changed_aux_step"]==(0 if arm==ARMS[0] else reasons[ACTIVE]) and
            record["active_fraction"]==reasons[ACTIVE]/updates and
            record["pathology_fallback_fraction"]==sum(reasons[k] for k in PATHOLOGY)/updates)


def physical_receipt(path, spec):
    saved=read(path,PHYSICAL)
    cfg=spec["admission"]
    controls=saved["exact_native_controls"]
    cells=saved["cells"]
    runtime = {"cuda":"12.8","device":"cuda","gpu":"NVIDIA L4","optimizer_graph_captured":False,
               "precision":"deterministic FP32 TF32 off","sdpa_flash_enabled":True,"torch":"2.8.0+cu128"}
    n=cfg["canary_timed_updates"]
    need(saved["study"]==spec["study"] and saved["lock_sha256"]==LOCK_PIN and
         saved["source_receipt_sha256"]==file_sha(HERE/"SOURCE_E340.safe.json") and
         saved["generated_only"] is True and saved["no_parent_checkpoints_or_held_opened"] is True and
         saved["passes_physical_canary"] is True and saved["runtime"]==runtime and
         0<saved["whole_application_s"]<=cfg["max_application_s"] and
         set(controls)==set(spec["architectures"]) and set(cells)=={
             f"{arch}/{arm}" for arch in spec["architectures"] for arm in spec["arms"]},
         "E340_physical_admission_incomplete")
    for arch, control in controls.items():
        common = control["inherited_strict_prefix_canary"]
        need(control["exact_native_steps"]==2 and control["native_gradient_model_and_AdamW_bits_equal"] is True and
             control["same_state_candidate_gate_exact"] is True and control["aux_prior_vjp_was_unused"] is True and
             common["checked_all_causal_label_cutoffs"]==24 and
             common["clamp_exact_restore"] is (True if arch=="K4-adaptive" else None) and
             all(common[k] is True for k in ("episode_reset_exact","valid_adaptive_change")),
             "E340_physical_step_or_prefix_parity_failed")
        initial=set()
        for arm in spec["arms"]:
            lane=cells[f"{arch}/{arm}"]
            t=lane["tests"]
            initial.add(lane["initial_model_sha256"])
            projection=(lane["startup_and_warm_s"]+cfg["projection_multiplier"]*lane["timed_wall_s"]*
                        spec["fit_updates"]/n+cfg["closeout_seconds"])
            peak=lane["peak_cuda"]
            need(lane["passes"] is True and lane["timed_updates"]==n and counters_match(t,n,arm) and
                 lane["offpath_vjps"]==3*n+t["actual_update_uses"]["changed_aux_step"] and
                 t["active_fraction"]>=cfg["active_fraction_min"] and
                 t["pathology_fallback_fraction"]<=cfg["pathology_fallback_fraction_max"] and
                 min(lane["timed_wall_s"],lane["timed_device_s"])>0 and
                 abs(lane["projected_training_s"]-projection)<=1e-10 and 0<projection<=cfg["max_projection_s"] and
                 0<peak["allocated_bytes"]<=peak["reserved_bytes"]<=cfg["cuda_reserved_bytes_max"],
                 "E340_physical_ceilings_or_counter_changed")
        need(len(initial)==1 and all(HEX.fullmatch(pin) for pin in initial), "initial_generated_arm_weight_mismatch")
    return saved


@dataclass(frozen=True)
class Inputs:
    lock: dict
    geometric: dict
    benchmark: dict
    physical: dict
    source: object
    reader: object
    inherited: dict
    prior: object
    adaptive: object
    model_plan: dict
    telemetry: object


def inputs(args, lock):
    physical=physical_receipt(args.canary,lock)
    g,geo=geometry(*ancestors(args.e337_stage,args.e337_safe,lock),lock)
    need(canonical(geo)==(HERE/"SOURCE_E340.safe.json").read_bytes(), "E340_fresh_role_commitment_mismatch")
    source,reader,inherited,prior,adaptive,model_plan=engine(args.e337_stage,lock)
    path=(args.e337_stage/"telemetry_e337.py").resolve()
    need(path.is_relative_to(args.e337_stage.resolve()) and file_sha(path)==TELEMETRY, "E337_probe_source_changed")
    sys.path.insert(0,str(args.e337_stage.resolve()))
    telemetry=import_module("telemetry_e337")
    need(Path(telemetry.__file__).resolve()==path, "unexpected_E337_probe_import")
    return Inputs(lock,g,geo,physical,source,reader,inherited,prior,adaptive,model_plan,telemetry)


def tape(c, scope, seed):
    return build_generated_tapes(c.source,c.adaptive,c.inherited,c.geometric,c.lock,scope,seed)


def apply_pure_roles(c):
    """Bind every ordered generated fit and causal tape with exact inherited checks."""
    scopes={"fit":np.asarray(c.geometric["fit_levels"]), "development":np.asarray(c.geometric["causal_development_levels"])}
    checker=c.source.RoleCustody(c.prior,scopes)
    canary=tape(c,"generated_canary",c.lock["generated_canary_seed"])
    need(canary.receipt==c.physical["canary_tape"], "real_physical_tape_did_not_reproduce")
    checker.admit(canary)
    dev=tape(c,"causal_development",c.lock["causal_development_seed"])
    checker.admit(dev)
    fit={}
    for seed in c.lock["seeds"]:
        current=tape(c,"fit",seed)
        checker.admit(current)
        fit[str(seed)]=current.receipt
        del current
    summary=checker.report()
    need(summary["unique_complete_input_episodes"]==len(canary.x)+len(dev.x)+sum(q["episodes"] for q in fit.values())
         and summary["previous_E290_held_rows_constructed_or_read"] is False,
         "E340_exact_episode_identity_count_changed")
    return {"fit":fit,"causal_development":dev.receipt,"canary":canary.receipt,"independent_role_check":summary}


def initial_pins(c):
    return {str(seed):{arch:c.prior.weight_pin(c.prior.model(c.model_plan,seed,arch,"cpu"))
                       for arch in c.lock["architectures"]} for seed in c.lock["seeds"]}


def probe_prematerialize(c):
    cr=torch.tensor(c.geometric["probe_calibration"],dtype=torch.long).reshape(c.lock["calibration_groups"],16,9)
    ar=torch.tensor(c.geometric["probe_assessment"],dtype=torch.long).reshape(c.lock["assessment_groups"],16,9)
    return cr,ar


def null_energy(c, carrier):
    true=c.source.values(c.adaptive,carrier)[0].double().numpy()
    return c.telemetry.block_sse(np.zeros_like(true),true)*16


def prepare_run(args,c):
    runtime=c.prior.runtime(c.model_plan,"cpu")
    need(runtime["torch"]==c.physical["runtime"]["torch"],"coordinator_requires_same_native_CPU_generator")
    roles=apply_pure_roles(c)
    _,assess=probe_prematerialize(c)
    denominators=null_energy(c,assess)
    need(np.all(np.isfinite(denominators)) and np.all(denominators.sum(0)>0),"invalid_E340_fixed_null_denominators")
    return {"study":c.lock["study"],"lock_sha256":LOCK_PIN,"stage_pin":args.stage_pin,
            "physical_canary_sha256":PHYSICAL,"E337_safe_sha256":c.lock["ancestors"]["e337_safe_sha256"],
            "source_receipt_sha256":file_sha(HERE/"SOURCE_E340.safe.json"),FRESH_STUDY_KEY:True,
            "roles":roles,"paired_init_weight_sha256":initial_pins(c),
            "ordered_assessment_teacher_null_sha256":c.source.typed_pin(denominators,"<f8"),
            "complete_fit_slots":len(exact_cell_order(c.lock)),"old_model_or_held_access":False}


def authenticate_prepared(args, spec):
    r=read(args.prepare,args.prepare_pin)
    need(r["study"]==spec["study"] and r["lock_sha256"]==LOCK_PIN and r["stage_pin"]==args.stage_pin and
         r["physical_canary_sha256"]==PHYSICAL and r["E337_safe_sha256"]==spec["ancestors"]["e337_safe_sha256"] and
         r["source_receipt_sha256"]==file_sha(HERE/"SOURCE_E340.safe.json") and r[FRESH_STUDY_KEY] is True and
         r["old_model_or_held_access"] is False and r["complete_fit_slots"]==30 and
         set(r["roles"]["fit"])==set(map(str,spec["seeds"])) and
         set(r["paired_init_weight_sha256"])==set(r["roles"]["fit"]) and
         HEX.fullmatch(r["ordered_assessment_teacher_null_sha256"]),"E340_prepared_scope_mismatch")
    return r


def moments(items):
    n=len(items)
    if not n:
        return {"count":0,"mean":None,"minimum":None,"maximum":None}
    a=np.asarray(items,dtype=np.float64)
    need(np.isfinite(a).all(),"nonfinite_E340_gradient_telemetry")
    return {"count":n,"mean":float(a.mean()),"minimum":float(a.min()),"maximum":float(a.max())}


def finite_model(model):
    return all(bool(torch.isfinite(v).all()) for v in model.parameters())


def optimizer_age(model,opt,used):
    need(len(opt.state)==len(list(model.parameters())) and
         {int(v["step"]) for v in opt.state.values()}=={used} and finite_model(model),
         "E340_optimizer_steps_or_finiteness_changed")


def norm(tensors):
    return float(torch.stack([v.detach().double().square().sum() for v in tensors]).sum().sqrt())


def run_train(c, model, opt, deck, arm, old, age, device, counters, selected_steps, *, application_started=None):
    o,cnt=defaultdict(list),0
    sz=c.lock["batch_episodes"]
    geometry=c.lock["instrument"]

    def body():
        nonlocal cnt
        model.train()
        for step in range(old,age):
            if application_started is not None and step % 64 == 0:
                time_guard(c,application_started,device)
            group=tuple(v[step*sz:(step+1)*sz] for v in deck)
            selected=step in selected_steps
            before=[x.detach().clone() for x in model.parameters()] if selected else None
            out=train_step(model,c.reader.predictor,opt,group,c.adaptive,arm,c.lock,counters)
            cnt+=out.offpath_vjp_count
            dec=out.decision
            n0,n1=dec.block_norms
            o["factor0_gradient_norm"].append(n0)
            o["factor1_gradient_norm"].append(n1)
            if n1>geometry["min_norm"]:
                o["factor0_to_factor1_norm_ratio"].append(n0/n1)
            if dec.cosine is not None:
                o["factor_gradient_cosine"].append(dec.cosine)
            o["symmetric_direction_separation_over_native_norm"].append(dec.separation_relative)
            if dec.reference_norm>geometry["min_norm"]:
                o["realized_auxiliary_over_native_gradient_norm"].append(
                    out.realized_auxiliary_norm/dec.reference_norm)
            need(agree(out.realized_auxiliary_norm,dec.reference_norm,geometry),
                 "realized_auxiliary_gradient_magnitude_failed")
            if selected:
                selected_steps[step]={
                    "same_update_pre_step_scalar_mse":float(out.scalar_loss.detach()),
                    "native_auxiliary_loss":float(out.native_auxiliary_loss.detach()),
                    "selected_auxiliary_loss":float(out.selected_auxiliary_loss.detach()),
                    "factor_losses":[float(x.detach()) for x in out.block_losses],
                    "native_aux_gradient_norm":dec.reference_norm,
                    "realized_aux_gradient_norm":out.realized_auxiliary_norm,
                    "composite_parameter_gradient_norm":norm([p.grad for p in model.parameters()]),
                    "actual_AdamW_parameter_step_norm":norm([p-v for p,v in zip(model.parameters(),before,strict=True)]),
                    "symmetric_gate_reason":dec.reason,
                }
        return cnt

    count, wall, event=c.prior.clocks(device,body)
    optimizer_age(model,opt,age)
    stats=counters.report()
    need(counters_match(stats,age-old,arm) and count==3*(age-old)+stats["actual_update_uses"]["changed_aux_step"],
         "E340_segment_exposure_or_VJP_count_changed")
    return {"wall_s":wall,"cuda_event_s":event,"updates":age-old,"counts":stats,"offpath_VJPs":count,
            "gradient_geometry":{k:moments(v) for k,v in o.items()}}


def causal_readout(c, model, dev, device):
    with torch.inference_mode():
        result, parts=c.reader.score_features(c.prior,c.adaptive,c.model_plan,model.eval(),dev,device)
    window=c.model_plan["window_order"].index("late")
    denominator=c.prior.normalizer()["value"]
    late=(parts["adapted"][:,window]/denominator).astype(np.float64).tolist()
    need(len(late)==c.lock["causal_development_episodes"] and all(isfinite(x) and x>=0 for x in late),
         "E340_ordered_causal_score_missing")
    return result,late


def full_probes(c, model, carriers, device):
    with torch.inference_mode():
        raw=[]
        for carrier in carriers:
            observed=c.telemetry.collect(model.eval(),c.adaptive,c.reader,carrier,device,c.lock,verify_replay=True)
            raw.append(c.telemetry.joined_surfaces(observed,c.source,c.adaptive,carrier))
    report, errors, denominator=c.telemetry.cases_summary(*raw)
    surfaces=report["surfaces"]
    oracle=surfaces["oracle_teacher_features"]
    need(oracle["joint_r2"]["raw_identity"]==1 and
         all(x>=.999 for x in oracle["r2_by_block"]["joint_affine"]) and all(
             abs(x)<=5e-8 for name in ("raw_unmodulated_scalars","crossed_cue_features")
             for x in surfaces[name]["r2_by_block"]["joint_affine"]),
         "E340_exact_positive_or_balanced_negative_probe_control_failed")
    # E337 block errors average over 16 views. Multiplication by 16 gives the
    # registered whole-family squared-error sums with no change of weighting.
    errs=errors["normalized_4"]["joint_affine"]*16
    denom=denominator*16
    need(np.array_equal(denom,null_energy(c,carriers[1])) and
         errs.shape==denom.shape==(c.lock["assessment_groups"],2),
         "E340_probe_group_null_or_fit_alignment_changed")
    return report,errs,denom


def time_guard(c,start,device):
    need(perf_counter()-start<=c.lock["admission"]["max_application_s"] and
         max(c.prior.memory(device).values())<=c.lock["admission"]["cuda_reserved_bytes_max"],
         "E340_application_or_allocator_limit")


def checkpoint(c, path, model):
    raw={k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()}
    with path.open("xb") as f:
        os.fchmod(f.fileno(),0o600)
        torch.save(raw,f)
        f.flush()
        os.fsync(f.fileno())
    restored=torch.load(path,map_location="cpu",weights_only=True)
    need(raw.keys()==restored.keys() and all(c.reader.same_bits(x,restored[k]) for k,x in raw.items()),
         "E340_new_checkpoint_readback_mismatch")
    return {"bytes":path.stat().st_size,"file_sha256":file_sha(path),"tensor_sha256":c.prior.weight_pin(model)}


def train_cell(args,c):
    start=perf_counter()
    prepared=authenticate_prepared(args,c.lock)
    runtime=c.prior.runtime(c.model_plan,"cuda")
    need(runtime==c.physical["runtime"],"physical_E340_runtime_changed")
    seed,arch,arm=exact_cell_order(c.lock)[args.cell]
    train=tape(c,"fit",seed)
    dev=tape(c,"causal_development",c.lock["causal_development_seed"])
    need(train.receipt==prepared["roles"]["fit"][str(seed)] and dev.receipt==prepared["roles"]["causal_development"],
         "matched_fit_or_causal_development_tape_changed")
    cpath=args.cells/f"cell-{args.cell:02d}"
    cpath.mkdir(exist_ok=False,mode=0o700)
    model=c.prior.model(c.model_plan,seed,arch,"cuda")
    optimizer=c.prior.optimize(c.model_plan,model,"cuda")
    weights=c.prior.weight_pin(model)
    need(weights==prepared["paired_init_weight_sha256"][str(seed)][arch] and not optimizer.state and
         all(v["fused"] is True and v["foreach"] is False for v in optimizer.param_groups),
         "fresh_registered_E340_initialization_or_optimizer_changed")
    x,y,t=(v.to("cuda") for v in train.fields()[:3])
    torch.cuda.reset_peak_memory_stats()
    by_age={}
    last=0
    selected={0:None,255:None,767:None,1535:None}
    late=None
    for age in c.lock["ages"]:
        segment=None
        if age:
            segment=run_train(c,model,optimizer,(x,y,t),arm,last,age,"cuda",CounterAudit(),selected,application_started=start)
        saved=checkpoint(c,cpath/f"checkpoint-{age}.pt",model)
        (dev_summary,late), seconds, brack=c.prior.clocks(
            "cuda",lambda:causal_readout(c,model,dev,"cuda"))
        need(c.prior.weight_pin(model)==saved["tensor_sha256"],"causal_development_changed_current_weights")
        by_age[str(age)]={"training_segment":segment,"new_checkpoint":saved,"causal_development":dev_summary,
                          "causal_wall_s":seconds,"causal_cuda_event_s":brack,
                          "allocator_peak_through_age":c.prior.memory("cuda")}
        last=age
        time_guard(c,start,"cuda")
    carriers=probe_prematerialize(c)
    (probes,errs,denoms), seconds, bracket=c.prior.clocks(
        "cuda",lambda:full_probes(c,model,carriers,"cuda"))
    need(c.source.typed_pin(denoms,"<f8")==prepared["ordered_assessment_teacher_null_sha256"] and
         c.prior.weight_pin(model)==by_age[str(last)]["new_checkpoint"]["tensor_sha256"] and
         all(x is not None for x in selected.values()),"E340_final_probe_control_or_selected_clock_changed")
    score_commit=write(cpath/"development-scores.private.json",{
        "study":c.lock["study"],"stage_pin":args.stage_pin,"prepare_sha256":args.prepare_pin,"cell":args.cell,
        "probe_group_order_sha256":c.benchmark["supports"]["assessment"]["group_sha256"],
        "causal_development_x_sha256":dev.receipt["x_sha256"],
        "normalized_affine_sse_by_ordered_group_and_block":errs.tolist(),
        "teacher_null_sse_by_ordered_group_and_block":denoms.tolist(),
        "native_late_nmse_by_ordered_episode":late,
    })
    time_guard(c,start,"cuda")
    return write(cpath/"terminal.safe.json",{
        "study":c.lock["study"],"stage_pin":args.stage_pin,"lock_sha256":LOCK_PIN,"prepare_sha256":args.prepare_pin,
        "physical_canary_sha256":PHYSICAL,"E337_safe_sha256":c.lock["ancestors"]["e337_safe_sha256"],
        "cell":args.cell,"seed":seed,"architecture":arch,"arm":arm,"runtime":runtime,
        "initial_model_sha256":weights,"same_seed_fit_commitment":train.receipt,
        "optimizer":c.model_plan["optimizer"],"optimizer_started_empty":True,
        "actual_optimizer_updates":last,"scalar_response_exposure":last*c.lock["batch_episodes"]*c.lock["episode_length"],
        "fitted_parameters":sum(v.numel() for v in model.parameters()),"ages":by_age,
        "actual_selected_composite_gradient_and_AdamW_update":{str(s):v for s,v in selected.items()},
        "new_E337_affine_probe":probes,"new_probe_wall_s":seconds,"new_probe_cuda_event_s":bracket,
        "private_score_sha256":score_commit,"allocator_peak":c.prior.memory("cuda"),
        "application_wall_s":perf_counter()-start,FRESH_STUDY_KEY:True,
        "old_model_or_held_access":False,"status":"complete",
    })


def reduce_local(lock, ordered, denominators, safe_telemetry):
    output={}
    for arch in lock["architectures"]:
        points,late={},{}
        for arm in lock["arms"]:
            points[arm]={seed:ordered[(seed,arch,arm)]["normalized_affine_sse_by_ordered_group_and_block"]
                         for seed in lock["seeds"]}
            late[arm]={seed:ordered[(seed,arch,arm)]["native_late_nmse_by_ordered_episode"] for seed in lock["seeds"]}
        output[arch]=reduce_architecture(points,denominators,late,lock)
    return {"prespecified_by_architecture":output,"both_architectures_pass_development_only":
            all(r["passes_development_only"] for r in output.values()),
            "matched_fit_telemetry_aggregate":safe_telemetry,"old_model_or_held_access":False}


def checked_cells(args,c,prepared):
    """First authenticate the complete 30-cell fit role, with score files still closed."""
    need(args.cells.is_dir() and not args.cells.is_symlink() and
         {p.name for p in args.cells.glob("cell-*")}=={f"cell-{i:02d}" for i in range(30)},
         "E340_requires_complete_30_cell_terminal_roster")
    known={}
    selected={"0","255","767","1535"}
    for idx,key in enumerate(exact_cell_order(c.lock)):
        seed,arch,arm=key
        folder=args.cells/f"cell-{idx:02d}"
        path=folder/"terminal.safe.json"
        need(folder.is_dir() and not folder.is_symlink() and path.is_file() and not path.is_symlink(),
             "E340_terminal_directory_or_file_untrusted")
        sha=file_sha(path)
        row=read(path,sha)
        need(row["study"]==c.lock["study"] and row["lock_sha256"]==LOCK_PIN and row["stage_pin"]==args.stage_pin and
             row["prepare_sha256"]==args.prepare_pin and row["physical_canary_sha256"]==PHYSICAL and
             row["E337_safe_sha256"]==c.lock["ancestors"]["e337_safe_sha256"] and row["runtime"]==c.physical["runtime"] and
             (row["cell"],row["seed"],row["architecture"],row["arm"])==(idx,*key) and
             row["same_seed_fit_commitment"]==prepared["roles"]["fit"][str(seed)] and
             row["initial_model_sha256"]==prepared["paired_init_weight_sha256"][str(seed)][arch] and
             row["actual_optimizer_updates"]==c.lock["fit_updates"] and
             row["scalar_response_exposure"]==c.lock["fit_updates"]*c.lock["batch_episodes"]*c.lock["episode_length"] and
             row["optimizer"]==c.model_plan["optimizer"] and row["optimizer_started_empty"] is True and
             row["fitted_parameters"]==c.model_plan["parameters"][arch] and
             row[FRESH_STUDY_KEY] is True and row["old_model_or_held_access"] is False and row["status"]=="complete" and
             0<row["application_wall_s"]<=c.lock["admission"]["max_application_s"] and
             max(row["allocator_peak"].values())<=c.lock["admission"]["cuda_reserved_bytes_max"] and
             set(row["actual_selected_composite_gradient_and_AdamW_update"])==selected and
             set(row["ages"])==set(map(str,c.lock["ages"])),
             "E340_immutable_fit_binding_changed")
        last=0
        for age in c.lock["ages"]:
            stage=row["ages"][str(age)]
            item=stage["training_segment"]
            m=stage["new_checkpoint"]
            need(HEX.fullmatch(m["tensor_sha256"]) and HEX.fullmatch(m["file_sha256"]) and 0<m["bytes"]<=1_000_000 and
                 0<stage["causal_wall_s"] and 0<stage["causal_cuda_event_s"],
                 "E340_invalid_observed_stage_scope")
            if age:
                update=age-last
                need(item["updates"]==update and counters_match(item["counts"],update,arm) and
                     item["offpath_VJPs"]==3*update+item["counts"]["actual_update_uses"]["changed_aux_step"] and
                     0<item["wall_s"] and 0<item["cuda_event_s"],
                     "E340_archived_stage_clock_or_counter_changed")
            else:
                need(item is None and m["tensor_sha256"]==row["initial_model_sha256"],"E340_age_zero_model_changed")
            last=age
        need(HEX.fullmatch(row["private_score_sha256"]) and 0<row["new_probe_wall_s"] and
             0<row["new_probe_cuda_event_s"],"E340_probe_stage_disposition_changed")
        known[key]=(folder,sha,row)
    return known


def reduce_run(args,c):
    prepared=authenticate_prepared(args,c.lock)
    terminals=checked_cells(args,c,prepared)
    by_fit,score_rows,seals={}, {}, {}
    denom=null_energy(c,probe_prematerialize(c)[1])
    need(c.source.typed_pin(denom,"<f8")==prepared["ordered_assessment_teacher_null_sha256"],
         "E340_reducer_recreated_a_different_teacher_null")
    for key,(path,sha,term) in terminals.items():
        score=read(path/"development-scores.private.json",term["private_score_sha256"])
        need(score["study"]==c.lock["study"] and score["stage_pin"]==args.stage_pin and
             score["prepare_sha256"]==args.prepare_pin and score["cell"]==term["cell"] and
             score["probe_group_order_sha256"]==c.benchmark["supports"]["assessment"]["group_sha256"] and
             score["causal_development_x_sha256"]==prepared["roles"]["causal_development"]["x_sha256"] and
             np.array_equal(np.asarray(score["teacher_null_sse_by_ordered_group_and_block"]),denom),
             "E340_private_score_role_or_order_changed")
        errs=np.asarray(score["normalized_affine_sse_by_ordered_group_and_block"])
        late=np.asarray(score["native_late_nmse_by_ordered_episode"])
        need(errs.shape==denom.shape and late.shape==(384,) and np.isfinite(errs).all() and
             np.isfinite(late).all() and errs.min()>=0 and late.min()>=0,
             "E340_private_score_array_invalid")
        final=term["ages"][str(c.lock["fit_updates"])]["causal_development"]["scores"]["adapted"]["late"]["nmse"]
        r2=term["new_E337_affine_probe"]["surfaces"]["normalized_4"]["r2_by_block"]["joint_affine"]
        need(np.allclose(r2,1-errs.sum(0)/denom.sum(0),rtol=0,atol=2e-12) and
             abs(final-float(late.mean()))<=2e-12,"E340_private_score_does_not_reconstruct_matched_aggregate")
        score_rows[key]=score
        safe={k:term[k] for k in ("ages","new_E337_affine_probe","new_probe_wall_s","new_probe_cuda_event_s",
                                "actual_selected_composite_gradient_and_AdamW_update","application_wall_s","allocator_peak",
                                "actual_optimizer_updates","scalar_response_exposure")}
        name="/".join(map(str,key))
        by_fit[name]=safe
        seals[name]=sha
    return {"study":c.lock["study"],"stage_pin":args.stage_pin,"lock_sha256":LOCK_PIN,
            "readiness_sha256":PHYSICAL,"prepare_sha256":args.prepare_pin,"E337_safe_sha256":c.lock["ancestors"]["e337_safe_sha256"],
            "all_30_matched_fit_terminals_authenticated":True,"all_fit_roles_completed_before_scored_data_opened":True,
            "terminal_safe_fit_sha256":seals,"role_commitments":c.benchmark["supports"],
            "assessment_pairing_group_count":c.lock["assessment_groups"],"causal_episode_count":c.lock["causal_development_episodes"],
            "same_reference_normalizer":c.prior.normalizer(),"bootstrap_draws":c.lock["bootstrap_draws"],
            "all_parent_held_roles_remain_closed":True,"native_source_or_earlier_model_read":False,
            **reduce_local(c.lock,score_rows,denom.tolist(),by_fit)}


def parse():
    p=ArgumentParser(description=__doc__)
    for k in ("e337-stage","e337-safe","canary"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--stage-pin",required=True)
    actions=p.add_subparsers(required=True,dest="command")
    ready=actions.add_parser("prepare")
    fit=actions.add_parser("fit")
    reduce=actions.add_parser("reduce")
    for action in (ready,reduce):
        action.add_argument("--output",type=Path,required=True)
    for action in (fit,reduce):
        action.add_argument("--prepare",type=Path,required=True)
        action.add_argument("--prepare-pin",required=True)
        action.add_argument("--cells",type=Path,required=True)
    fit.add_argument("--cell",type=int,choices=range(30),required=True)
    return p.parse_args()


def main():
    os.umask(0o077)
    args=parse()
    require_files={"E340_STAGE.sha256","run_e340.py","PROSPECTIVE_E340.md","LOCK_E340.json"}
    need(require_files.issubset(check_manifest(MANIFEST,args.stage_pin)),"E340_training_manifest_missing_files")
    check_manifest("E340_STAGE.sha256",BASE_PIN)
    c=inputs(args,plan())
    if args.command=="fit":
        need(args.cells.is_dir() and not args.cells.is_symlink(),"E340_fits_output_root_not_owner_directory")
        pin=train_cell(args,c)
    elif args.command=="prepare":
        value=prepare_run(args,c)
        pin=write(args.output,value)
    else:
        torch.set_num_threads(1)
        value=reduce_run(args,c)
        pin=write(args.output,value)
    print(pin,flush=True)


if __name__=="__main__":
    main()
