"""E225 blinded joint-coordinate intervention and numeric release arithmetic."""
from hashlib import sha256
import json
from math import fsum, isfinite, sqrt
from pathlib import Path

from common import checked, require
from crossover import MODES
from decomposition import historical
from generated_qualification import HERE as E222, lock_and_ancestry
from geometry import raw_equal
from run_layerwise import locked as e214_inputs
from symmetric_edit import FixedPredecessorEdit, GRID, apply, plan_edits

HERE=Path(__file__).resolve().parent
SITES=("final_norm_input","layer_07.ingress")
CENTERS=("a","b")
ROLES=("true_center","sham_center")
ARMS=("projected","rotated")
ACTIVE=MODES[2:]
RMS_KEYS=("raw_interaction_coefficient_rms","projected_interaction_coefficient_rms","rotated_interaction_coefficient_rms",
          "projected_realized_displacement","rotated_realized_displacement","projected_bf16_cast_rms","rotated_bf16_cast_rms")


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def configure():
    cfg,parent,e214,source,base,models=e214_inputs()
    lock=json.loads((HERE/"E225_LOCK.json").read_bytes())
    e222=lock_and_ancestry()
    require(sha(E222/"E222_STAGE.sha256")==lock["e222_manifest_sha256"]
            and sha(E222/"PROTOCOL.md")==lock["e222_protocol_sha256"]
            and sha(E222/"LOCK.json")==lock["e222_lock_sha256"]
            and tuple(lock["boundary_independent_order"])==SITES and lock["sites_measured_separately"] is True
            and lock["model"]==e214["checkpoints"][0]==[0,"untouched","pretrained"]
            and lock["e200_score_seal_sha256"]==e214["e200_score_seal_sha256"]
            and source["rows"]==lock["native_words"]==256 and source["target_tokens"]==lock["native_teacher_forced_steps"]==283
            and source["b8_batches_per_mode"]==lock["b8_batches"]==33 and cfg["batch"]==8
            and source["held_wire_sha256"]==parent["source_wire_sha256"],
            "historical source, fixed sites, E222 artifact or untouched roster changed")
    for line in (E222/"E222_STAGE.sha256").read_text().splitlines():
        pin,name=line.split("  ",1)
        require("/.." not in name and not name.startswith(("/",".")) and sha(E222/name)==pin,
                "source-only E222 continuation closure changed")
    return cfg,parent,e214,source,base,models,e222,lock


def check_e222(path,pin,cfg,e214,source,e222,lock):
    result=checked(path,pin)
    shaped={str(x["ceiling"]):cfg["batch"]*x["max_target_tokens"] for x in source["width_buckets"]}
    require(result["study"]==e222["study"] and result["native_fill"] is None and result["native_wire_available"] is False
            and result["role_map_available"] is False and result["generated_only"] is True
            and result["runtime"]==cfg["runtime"] and result["e214_loaded_same_model_registry"] is True
            and result["generated_numeric_and_raw_parity_passed"] is True
            and result["protocol_sha256"]==lock["e222_protocol_sha256"] and result["lock_sha256"]==lock["e222_lock_sha256"]
            and 0<result["elapsed_seconds"]<e214["limits"]["application_s"]
            and 0<result["peak_device_bytes"]<=e214["limits"]["allocator_cap_bytes"],
            "E222 generated GPU admission is incomplete or failed")
    reports=result["generated_reports"]
    tags={"-".join(map(str,parts)) for parts in e214["checkpoints"]}
    require(set(reports)==tags, "E222 generated GPU assignment coverage changed")
    for item in reports.values():
        require(set(item["widths"])==set(shaped) and set(item["teacher_forcing"])==set(SITES),
                "E222 generated GPU ceiling coverage changed")
        for width,boundaries in item["widths"].items():
            require(set(boundaries)==set(SITES), "E222 generated GPU fixed boundaries missing")
            for boundary in boundaries.values():
                v=boundary["by_blind_center"]
                require(boundary["target_predecessor_coordinates"]==shaped[width]
                        and boundary["no_hook_gather_and_scatter_noop_bits_equal_all_ten"]
                        and boundary["exact_non_target_bits_all_edits"] and boundary["all_live_numeric_gates_passed"]
                        and set(v)==set(CENTERS) and all(d["live_numerical_gate_passed"] for d in v.values()),
                        "E222 generated GPU precision or fixed-coordinate gate missed")
        for test in item["teacher_forcing"].values():
            require(test["earlier_prediction_bits_equal"] and test["later_base_changes"]>0
                    and test["edited_branch_early_comparisons"]==16
                    and all(a["base_gate"] and a["future_mutant_gate"]
                            for a in test["numeric_gate_cross_reference"]),"E222 generated GPU causal prefix canary missed")
    return {"external_generated_e222_receipt_sha256":pin,"generated_e222_assigned_job":lock["e222_generated_job_id"],
            "generated_e222_shape_and_precision_admission":True}


def mode_name(c,g):
    return f"center_{c}_slot_{g[0]}_content_{g[1]}"


def dual_capture(dec,b,mode):
    with FixedPredecessorEdit(dec,SITES[0],b) as later, FixedPredecessorEdit(dec,SITES[1],b) as earlier:
        logits=dec.logits(b,mode)
    require(later.called==earlier.called==1 and later.state is not None and earlier.state is not None,
            "joint unmodified state capture missed the exact frozen boundaries")
    return logits,{SITES[0]:later.state,SITES[1]:earlier.state}


def reduce(dec,b,z):
    return historical(*dec.reduce(z,b.gold),b)


def suite(dec,b,e222,compare_no_hook=False):
    torch=dec.torch
    original={}; baselines={}; state={}
    for m in MODES:
        got,h=dual_capture(dec,b,m)
        require(got.dtype==torch.bfloat16 and bool(torch.isfinite(got).all()),"baseline does not have finite BF16 vocabulary scores")
        if compare_no_hook:
            require(raw_equal(torch,got,dec.logits(b,m)),"E225 combined captures differ from independent no-hook logits")
        original[m]=reduce(dec,b,got)
        baselines[m]=got
        state[m]=h
    measurements={}; edited={}
    parity=0
    for site in SITES:
        edited[site]={a:{} for a in ARMS}
        measurements[site]={}
        for m in MODES:
            q,_=apply(dec,site,b,m,"exact_noop",state[m][site])
            require(raw_equal(torch,q,baselines[m]),"E225 physical no-op altered baseline vocabulary bits")
            parity+=1
        for c in CENTERS:
            raw={g:state[mode_name(c,g)][site] for g in GRID}
            p=plan_edits(torch,raw,e222["limits"])
            measurements[site][c]=p.telemetry
            for arm,patches in (("projected",p.projected),("rotated",p.rotated)):
                for g in GRID:
                    mode=mode_name(c,g)
                    out,_=apply(dec,site,b,mode,patches[g],raw[g])
                    require(out.dtype==torch.bfloat16 and bool(torch.isfinite(out).all()),
                            "E225 patched logits changed dtype or became nonfinite")
                    edited[site][arm][mode]=reduce(dec,b,out)
    require(parity==2*len(MODES) and all(set(x)==set(ACTIVE) for y in edited.values() for x in y.values()),
            "original exact or symmetric edit branch denominator changed")
    return original,edited,{"raw_noop_bit_comparisons":parity,"target_steps":len(b.gold),
                             "by_fixed_site":measurements}


def numeric_pool(rows,e222,expected_n):
    threshold=e222["limits"]
    require(rows and sum(b["target_steps"] for b in rows)==expected_n
            and all(b["raw_noop_bit_comparisons"]==2*len(MODES) for b in rows),
            "native exact no-op or bounded original target count does not reconcile")
    out={}
    for site in SITES:
        out[site]={}
        for c in CENTERS:
            bands=[r["by_fixed_site"][site][c] for r in rows]
            weights=[row["target_steps"] for row in rows]
            require(all(x["positions"]==w and x["hidden_width"]==bands[0]["hidden_width"]
                        and x["pointwise_rounding_bound_max_abs_excess"]<=x["planned_effect_tolerance"]
                        and x["planned_marginal_max_abs_error"]<=x["planned_effect_tolerance"]
                        for x,w in zip(bands,weights,strict=True)),
                        "target coordinate or inherited E052 structural rounding guard changed")
            def pooled(k):
                v=[x[k] for x in bands]
                require(all(isinstance(y,(int,float)) and isfinite(y) and y>=0 for y in v),"invalid BF16 telemetry")
                return sqrt(fsum(w*y*y for w,y in zip(weights,v,strict=True))/expected_n)
            numbers={k:pooled(k) for k in RMS_KEYS}
            drift=[]
            for key in ("projected_intercept_first_second_rms_drift","rotated_intercept_first_second_rms_drift"):
                values=[x[key] for x in bands]
                require(all(len(y)==3 and all(isfinite(z) and z>=0 for z in y) for y in values),
                        "invalid fixed marginal telemetry")
                drift.extend(sqrt(fsum(w*y[i]**2 for w,y in zip(weights,values,strict=True))/expected_n) for i in range(3))
            raw=numbers["raw_interaction_coefficient_rms"]
            p=numbers["projected_realized_displacement"]
            s=numbers["rotated_realized_displacement"]
            projected=numbers["projected_interaction_coefficient_rms"]
            checks={"live":raw>threshold["minimum_live_interaction_rms"],
                    "projected_suppressed":projected<=raw*threshold["max_projected_fraction"],
                    "both_displacements_match_intended":max(abs(p-raw),abs(s-raw))<=raw*threshold["max_displacement_drift_ratio"],
                    "between_arm_displacements_match":abs(p-s)<=raw*threshold["max_displacement_mismatch_ratio"],
                    "intercept_and_main_effect_drift_bounded":max(drift)<=raw*threshold["max_marginal_and_anchor_drift_ratio"]}
            out[site][c]={**numbers,"maximum_pooled_marginal_drift":max(drift),"checks":checks,
                    "pooled_gate_passed":all(checks.values()),
                    "root_weighted_position_denominator":expected_n,
                    "projected_residual_fraction":projected/raw if raw else None,
                    "realized_displacement_mismatch_fraction":abs(p-s)/raw if raw else None,
                    "batch_numeric_gate_misses":sum(not t["live_numerical_gate_passed"] for t in bands)}
    return out


def pool_pass(table):
    return all(x["pooled_gate_passed"] for d in table.values() for x in d.values())
