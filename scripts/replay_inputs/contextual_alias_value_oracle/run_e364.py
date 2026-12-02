"""Standalone E364 physical admission, matched cells, and aggregate-only reducer."""
from argparse import ArgumentParser
from pathlib import Path
import json
import math
import os
import re
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from intervention_e364 import assessment_batch, calibration_batch
from metrics_e364 import (COMPONENTS, FAMILIES, GROUPS, ROSTER, SEEDS, audit_cell,
                          cal_direction, reduce, row_readout)
from source_e364 import (BATCH, WIDTH, before_source_seal, make_panel, require)


HERE = Path(__file__).resolve().parent
STUDY = "kam-e364-oracle-alias-values-v1"
PROTOCOL = "8156319b28f71ec60f68ef00aeec87409021e4a8a9830673b62d3c3b41a807d1"
SOURCE = "8063a31d00e5089d4cbbe72bd51ca5fc2920085748a05c28929d6081af426fcf"
PARENT_E357_STAGE = "595bc3e7125f438b7259ebfde3bb46bc9403d95d9b67cca2c6b9eaf631864d2a"
PARENT_E357_RESULT = "1258f93c00c2a125f1bcc9dbd6dd077b518b4f41039033ae0157d6bd668a4549"
PARENT_E357_PROSPECT = "ecd33a319aae62436a0c3e7a7789682804890fda5008ed0ee692f4307d1adafb"
PARENT_E322_STAGE = "0da23f15b7929d43b18bdee446eb3e069ab4f209575c52412a693ccd16ba6f75"
MANIFEST = "E364_STAGE.sha256"
MAX_BYTES = 6*1024**3
MAX_RELEASE_SECONDS = 520
MAX_APP_SECONDS = 650
ASSESSMENT_BATCHES, CALIBRATION_BATCHES = 48, 12
ASSESSMENT_GRID_FORWARDS = 12
HEX = re.compile(r"[0-9a-f]{64}\Z")


def metadata(stage, result):
    return {"study": STUDY, "protocol_sha256": PROTOCOL, "source_sha256": SOURCE,
            "stage_manifest_sha256": stage, "E357_stage_manifest_sha256": PARENT_E357_STAGE,
            "E357_aggregate_sha256": result, "E322_stage_manifest_sha256": PARENT_E322_STAGE}


def own_file(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_mode & 0o077 == 0,
            "E364_owner_terminal_receipt_missing_or_unsealed")


def measured_clock(clocks):
    return (type(clocks) is dict and set(clocks)=={"wall_seconds","cuda_event_seconds"}
            and all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in clocks.values()))


def memory_ok(m):
    return (type(m) is dict and set(m)=={"allocated_bytes","reserved_bytes"}
            and all(type(x) is int for x in m.values())
            and 0 < m["allocated_bytes"] <= m["reserved_bytes"] <= MAX_BYTES)


def positive(x):
    return type(x) in (float,int) and math.isfinite(x) and x>0


def guard(old, start):
    mem = old.peak("cuda")
    require(memory_ok(mem) and monotonic()-start<=MAX_APP_SECONDS,"E364_allocator_or_application_cap")
    return mem


def import_ancestors(args, checked_stage=True):
    # Bootstrap only digest-authenticated predecessor source modules.
    import hashlib
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    where = args.e357_stage.resolve()
    manifest = where/"E357_STAGE.sha256"
    require(manifest.is_file() and not manifest.is_symlink() and sha(manifest)==PARENT_E357_STAGE,
            "E364_predecessor_stage_manifest_changed")
    needed = {"run_e357.py","causal_e357.py","PROSPECTIVE_E357.md"}
    observed = set()
    for line in manifest.read_text().splitlines():
        pin, name = line.split(maxsplit=1)
        if name in needed:
            path = where/name
            require(name not in observed and path.is_file() and not path.is_symlink() and sha(path)==pin,
                    "E364_predecessor_module_changed")
            observed.add(name)
    require(observed==needed, "E364_predecessor_required_modules_missing")
    sys.path.insert(0,str(where))
    import run_e357 as prev
    require(Path(prev.__file__).resolve()==where/"run_e357.py"
            and Path(sys.modules["causal_e357"].__file__).resolve()==where/"causal_e357.py",
            "E364_predecessor_import_shadowed")
    if checked_stage:
        files = prev.verify_tree(HERE,MANIFEST,args.stage_pin)
        require({"PROSPECTIVE_E364.md","SOURCE_E364.safe.json","run_e364.py","source_e364.py",
                 "intervention_e364.py","metrics_e364.py"}<=files, "E364_stage_closure")
    require(prev.digest(HERE/"PROSPECTIVE_E364.md")==PROTOCOL
            and prev.digest(HERE/"SOURCE_E364.safe.json")==SOURCE, "E364_changed_local_prospect_or_source")
    p,cfg,source,base,e332,geo = prev.engine(args.e332_stage.resolve())
    require(tuple(prev.ROSTER)==ROSTER and tuple(p["paired_seeds"])==SEEDS
            and tuple(cfg.ARMS)==FAMILIES and prev.PARENT_E322==PARENT_E322_STAGE
            and p["updates"]==2048,"E364_parent_parameter_and_cell_law_changed")
    result = prev.read(args.e357_result,PARENT_E357_RESULT)
    require(result.get("protocol_sha256")==PARENT_E357_PROSPECT and
            result.get("stage_manifest_sha256")==PARENT_E357_STAGE and result.get("matched_cells")==len(ROSTER)
            and result.get("original_E322_held_read") is False
            and result.get("original_E322_held_release_changed") is False
            and result.get("decisions",{}).get("complete_causal_answer_transfer") is False
            and result.get("E332_authorization_sha256")==prev.PARENT_E332_AUTHORIZATION
            and result.get("E332_result_sha256")==prev.PARENT_E332_RESULT, "E364_parent_negative_result_not_exact")
    return SimpleNamespace(prev=prev,p=p,cfg=cfg,source=source,base=base,e332=e332,geo=geo,result=result)


def source_check(env, auth=None):
    panels, receipt = before_source_seal(env.p,env.source,env.geo,env.prev,env.result,auth)
    require(receipt==env.prev.read(HERE/"SOURCE_E364.safe.json",SOURCE), "E364_new_source_did_not_reconstruct")
    return panels, receipt


def generated_panel(env):
    import source_e301 as grammar
    pairs = env.source.directed(env.source.pair_plan(env.p)["fit"])[:16]
    x,y = grammar.materialize(env.p,pairs,364193,364229,WIDTH)
    return make_panel(x,y,grammar)[0]


def all_bits_equal(left,right):
    if type(left) is dict and type(right) is dict:
        return left.keys()==right.keys() and all(all_bits_equal(a,right[k]) for k,a in left.items())
    if type(left) is np.ndarray and type(right) is np.ndarray:
        return left.dtype==right.dtype and left.shape==right.shape and left.tobytes()==right.tobytes()
    return left==right


def physical_canary(args,env,start):
    from fixture_e364 import exact_generated_witnesses

    old = env.cfg.old
    runtime = old.runtime(env.p,"cuda")
    torch.cuda.reset_peak_memory_stats()
    witness = exact_generated_witnesses()
    require(all(witness.values()),"E364_generated_rational_control_failed")
    source_check(env)
    panel = generated_panel(env)
    measured = {}
    for family in FAMILIES:
        model = old.make(env.p,SEEDS[0],family,"cuda").eval().requires_grad_(False)
        iterations = {}
        for i in (0,1):
            batch = panel.batch(i,0)
            call = lambda: assessment_batch(batch,old,env.base,model,"cuda")
            cal = lambda: calibration_batch(batch,old,env.base,model,"cuda")
            ref, cal_ref = call(), cal()
            trials, cal_trials = [], []
            for _ in range(2):
                outcome, timing = old.measure("cuda",call)
                predictor, cal_timing = old.measure("cuda",cal)
                require(measured_clock(timing) and measured_clock(cal_timing)
                        and all_bits_equal(ref,outcome) and all_bits_equal(cal_ref,predictor),
                        "E364_repeated_generated_grid_clock_or_exact_bits")
                trials.append(timing)
                cal_trials.append(cal_timing)
            iterations[str(i)] = {"assessment":trials,"calibration":cal_trials,
                                  "full_repeated_bits_exact":True,
                                  "max_accounting_errors":ref["accounting"]}
        measured[family] = iterations
        del model
        guard(old,start)
    elapsed = monotonic()-start
    memory = guard(old,start)
    a, c = projection_inputs(measured)
    estimate = elapsed + ASSESSMENT_BATCHES*a + CALIBRATION_BATCHES*c + 40
    return {**metadata(args.stage_pin,PARENT_E357_RESULT),"runtime":runtime,
            "generated_only_no_parent_checkpoint_or_old_held":True,"exact_rational_witnesses":witness,
            "same_shape_full_grid":measured,"measured_canary_setup_and_elapsed_s":elapsed,
            "worst_warmed_B64_assessment_s":a,"worst_warmed_B64_calibration_s":c,
            "projected_full_cell_seconds":estimate,"physical_allocator_peaks":memory,
            "assessment_batches":ASSESSMENT_BATCHES,"calibration_batches":CALIBRATION_BATCHES,
            "forward_calls_per_cell":ASSESSMENT_BATCHES*ASSESSMENT_GRID_FORWARDS+CALIBRATION_BATCHES,
            "passes":bool(estimate<=MAX_RELEASE_SECONDS)}


def projection_inputs(measured):
    require(type(measured) is dict and set(measured)==set(FAMILIES), "E364_canary_four_family_scope")
    a,c = [],[]
    for result in measured.values():
        require(set(result)=={"0","1"},"E364_canary_both_orientations")
        for v in result.values():
            require(set(v)=={"assessment","calibration","full_repeated_bits_exact","max_accounting_errors"}
                    and v["full_repeated_bits_exact"] is True
                    and set(v["max_accounting_errors"])=={
                        "late_delta_max_rel_error","mediator_max_rel_error",
                        "early_normalized_head_margin_error_max_abs","late_normalized_head_margin_error_max_abs"}
                    and all(type(e) in (float,int) and math.isfinite(e) and e>=0 for e in
                            v["max_accounting_errors"].values())
                    and all(v["max_accounting_errors"][key]<=2e-6
                            for key in ("late_delta_max_rel_error","mediator_max_rel_error")),
                    "E364_canary_full_scope_not_exact")
            require(all(type(v[k]) is list and len(v[k])==2 and all(measured_clock(x) for x in v[k])
                        for k in ("assessment","calibration")),"E364_canary_missing_warmed_repeats")
            a.extend(x["wall_seconds"] for x in v["assessment"])
            c.extend(x["wall_seconds"] for x in v["calibration"])
    return max(a),max(c)


def check_canary(body,stage,p):
    exact_fields = metadata(stage,PARENT_E357_RESULT)
    conf = p["runtime"]
    runtime = body.get("runtime",{})
    require(all(body.get(k)==v for k,v in exact_fields.items())
            and runtime.get("device")=="cuda" and runtime.get("gpu")==conf["gpu"]
            and runtime.get("torch")==conf["torch"] and runtime.get("cuda")==conf["cuda"]
            and runtime.get("precision")==conf["cuda_precision"] and runtime.get("tf32") is False
            and body.get("generated_only_no_parent_checkpoint_or_old_held") is True
            and body.get("passes") is True and body.get("assessment_batches")==ASSESSMENT_BATCHES
            and body.get("calibration_batches")==CALIBRATION_BATCHES
            and body.get("forward_calls_per_cell")==ASSESSMENT_BATCHES*ASSESSMENT_GRID_FORWARDS+CALIBRATION_BATCHES
            and body.get("exact_rational_witnesses") and all(x is True for x in body["exact_rational_witnesses"].values())
            and memory_ok(body.get("physical_allocator_peaks")), "E364_physical_generated_canary_not_qualified")
    a,c = projection_inputs(body["same_shape_full_grid"])
    elapsed = body["measured_canary_setup_and_elapsed_s"]
    require(positive(elapsed) and a==body["worst_warmed_B64_assessment_s"] and c==body["worst_warmed_B64_calibration_s"]
            and body["projected_full_cell_seconds"]==elapsed+ASSESSMENT_BATCHES*a+CALIBRATION_BATCHES*c+40
            and body["projected_full_cell_seconds"]<=MAX_RELEASE_SECONDS, "E364_physical_projection_gate_failed")
    return runtime


def prior_authority(args,env):
    auth,roster = env.prev.authority(args,env.p,env.cfg)
    require(tuple((x["seed"],x["family"]) for x in roster)==ROSTER
            and env.result["E332_authorization_sha256"]==env.prev.digest(args.e332_authorization),
            "E364_parent_or_matched_fit_roster_changed")
    return auth,roster


def load_parent(env, args, record):
    if not args.fits.is_dir() or args.fits.is_symlink():
        raise ValueError("E364_original_60_fit_directory_invalid")
    native_dir = args.fits/f"cell-{record['slot']:02d}"
    require(native_dir.is_dir() and not native_dir.is_symlink(),"E364_original_fit_path_invalid")
    native = env.prev.read(native_dir/"receipt.json",record["E322_receipt_sha256"])
    final = native["trajectory"][-1]
    require((native["cell"],native["seed"],native["arm"],native["objective"])==
            (record["slot"],record["seed"],record["family"],"true-address")
            and native["terminal_status"]=="complete" and native["held_wires_constructed"] is False
            and final["age"]==2048 and final["checkpoint_file"]=="checkpoint-2048.pt"
            and final["checkpoint_sha256"]==record["final_file_sha256"]
            and final["tensors_sha256"]==record["final_tensor_sha256"], "E364_original_parent_fit_lock")
    return env.e332.load_model(env.cfg.old,env.p,env.base,"cuda",record["family"],record["seed"],
                               native_dir/"checkpoint-2048.pt",record)


def component_earlier_counts(panel):
    return np.bincount(panel.components,
                       weights=(panel.sham_value < panel.target).sum(axis=(0,2)),
                       minlength=COMPONENTS).astype(int).tolist()


def run_cell(args,env,canary,runtime,auth,roster,start):
    old = env.cfg.old
    require(old.runtime(env.p,"cuda")==runtime and 0<=args.cell<len(ROSTER),
            "E364_invalid_cell_or_runtime")
    torch.cuda.reset_peak_memory_stats()
    panels, receipt = source_check(env,auth)
    record = roster[args.cell]
    model = load_parent(env,args,record)
    cal_panel, cal_scorer = panels["calibration"]
    cal_observed = []
    for i in (0,1):
        cal_observed.append(np.concatenate([calibration_batch(cal_panel.batch(i,j),old,env.base,model,"cuda")
                                           for j in range(0,cal_panel.nrows,BATCH)]).reshape(cal_panel.groups,4,8))
    # Calibration readout is frozen before the first assessment forward.
    axis, cal = cal_direction(np.stack(cal_observed),cal_scorer.answer)
    guard(old,start)
    panel, scorer = panels["assessment"]
    observed = []
    for d in (0,1):
        blocks = []
        for offset in range(0,panel.nrows,BATCH):
            blocks.append(assessment_batch(panel.batch(d,offset),old,env.base,model,"cuda"))
            guard(old,start)
        observed.append(blocks)
    require(sum(map(len,observed))==ASSESSMENT_BATCHES and len(cal_observed)*cal_panel.nrows//BATCH==CALIBRATION_BATCHES
            and env.base.parameter_pin(model)==record["final_tensor_sha256"], "E364_weights_changed_or_batch_grid_incomplete")
    metrics = row_readout(observed,panel,scorer,axis)
    component_denom = component_earlier_counts(panel)
    audit_cell(metrics,component_denom)
    key_summary = observed[0][0]["accounting"]
    errors = {k:max(row["accounting"][k] for direction in observed for row in direction) for k in key_summary}
    hw = {"allocator_peaks":guard(old,start),"wall_s":monotonic()-start,
          "admission_projected_seconds":canary["projected_full_cell_seconds"]}
    return {**metadata(args.stage_pin,PARENT_E357_RESULT),"status":"complete",
            "canary_sha256":args.canary_pin,"cell":args.cell,"exact_parent_fit":record,
            "complete_grid_and_stock_locality_pass":True,"parent_held_touched":False,
            "parent_E332_authorization_sha256":env.prev.PARENT_E332_AUTHORIZATION,
            "assessment_batches":ASSESSMENT_BATCHES,"calibration_batches":CALIBRATION_BATCHES,
            "assessment_contexts":GROUPS,"allocated_runtime":runtime,"earlier_component_counts":component_denom,
            "local_calibration_probe":cal,"max_observed_accounting_errors":errors,"hardware":hw,
            "component_sums_counts":metrics}


def safe_reduce(args,env,canary,runtime,auth,roster):
    require(args.cells.is_dir() and not args.cells.is_symlink()
            and set(p.name for p in args.cells.glob("cell-*.json"))==
            {f"cell-{i:02d}.json" for i in range(len(roster))}, "E364_terminal_full_array_required")
    panels, receipt = source_check(env,auth)
    counts = component_earlier_counts(panels["assessment"][0])
    staged, pins, details, clocks = {}, [], [], []
    required = metadata(args.stage_pin,PARENT_E357_RESULT)
    for i,(key,record) in enumerate(zip(ROSTER,roster,strict=True)):
        path = args.cells/f"cell-{i:02d}.json"
        own_file(path)
        cell = env.prev.read(path)
        require(all(cell.get(k)==v for k,v in required.items()) and cell.get("status")=="complete"
                and cell.get("canary_sha256")==args.canary_pin and cell.get("cell")==i
                and cell.get("complete_grid_and_stock_locality_pass") is True and cell.get("parent_held_touched") is False
                and cell.get("assessment_batches")==ASSESSMENT_BATCHES and cell.get("calibration_batches")==CALIBRATION_BATCHES
                and cell.get("assessment_contexts")==GROUPS and cell.get("allocated_runtime")==runtime
                and cell.get("parent_E332_authorization_sha256")==env.prev.PARENT_E332_AUTHORIZATION
                and cell.get("exact_parent_fit")==record and cell.get("earlier_component_counts")==counts,
                "E364_terminal_model_or_custody_pin_failed")
        h, probe, err = (cell.get(k, {}) for k in ("hardware","local_calibration_probe","max_observed_accounting_errors"))
        require(memory_ok(h.get("allocator_peaks")) and positive(h.get("wall_s"))
                and h["wall_s"]<=MAX_APP_SECONDS and h.get("admission_projected_seconds")==canary["projected_full_cell_seconds"]
                and type(probe.get("axis_sha256")) is str and HEX.fullmatch(probe["axis_sha256"])
                and probe["fit_rows"]==768 and (probe["axis_norm"]==0 or positive(probe["axis_norm"]))
                and probe["calibration_prediction_conditioned"] is False
                and probe["nonzero"] is (probe["axis_norm"]>0)
                and len(err)==4 and all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in err.values())
                and err["mediator_max_rel_error"]<=2e-6 and err["late_delta_max_rel_error"]<=2e-6,
                "E364_terminal_numerical_or_clock_pin_failed")
        staged[key] = cell["component_sums_counts"]
        pins.append(env.prev.digest(path))
        details.append({"seed":key[0],"family":key[1],"calibration_axis_norm":probe["axis_norm"],
                        "calibration_axis_commitment":probe["axis_sha256"],"numeric_accounting":err})
        clocks.append(h["wall_s"])
    return {**metadata(args.stage_pin,PARENT_E357_RESULT),
            "parent_E332_authorization_sha256":env.prev.PARENT_E332_AUTHORIZATION,
            "canary_sha256":args.canary_pin,"parent_held_touched":False,
            "scope":"generated_first_alias_frozen_E322_development_alias_pairs_known_address",
            "source":receipt,"exact_completed_cells":len(staged),"terminal_receipt_sha256":pins,
            "physical_runtime":runtime,"technical_cell_bounds":{"max_wall_s":max(clocks),
                "admission_projected_s":canary["projected_full_cell_seconds"],"by_cell":details},
            "uncertainty":{"fixed_seed_components":12,"fixed_seeds":list(SEEDS),"draws":8192,
                           "component_seed":364271,"seed_resample_seed":364273,
                           "eligibility_aggregation":"ratio_of_paired_component_sums_to_common_eligible_rows"},
            "no_rows_logits_operands_or_weights_exported":True,**reduce(staged,counts)}


def main():
    start = monotonic()
    parser = ArgumentParser()
    parser.add_argument("--stage-pin",required=True)
    parser.add_argument("--e357-stage",type=Path,required=True)
    parser.add_argument("--e332-stage",type=Path,required=True)
    parser.add_argument("--e357-result",type=Path,required=True)
    stages = parser.add_subparsers(dest="stage",required=True)
    for name in ("canary","cell","reduce"):
        phase = stages.add_parser(name)
        phase.add_argument("--output",type=Path,required=True)
        if name in ("cell","reduce"):
            phase.add_argument("--e332-result",type=Path,required=True)
            phase.add_argument("--e332-authorization",type=Path,required=True)
            phase.add_argument("--canary",type=Path,required=True)
            phase.add_argument("--canary-pin",required=True)
            if name=="cell":
                phase.add_argument("--fits",type=Path,required=True)
                phase.add_argument("--cell",type=int,required=True)
            else:
                phase.add_argument("--cells",type=Path,required=True)
    args = parser.parse_args()
    require(HEX.fullmatch(args.stage_pin) and not args.output.exists() and not args.output.is_symlink(),
            "E364_terminal_output_must_be_new_and_stage_pinned")
    os.umask(0o077)
    env = import_ancestors(args)
    if args.stage=="canary":
        result = physical_canary(args,env,start)
    else:
        own_file(args.canary)
        canary = env.prev.read(args.canary,args.canary_pin)
        runtime = check_canary(canary,args.stage_pin,env.p)
        auth,roster = prior_authority(args,env)
        if args.stage=="cell":
            result = run_cell(args,env,canary,runtime,auth,roster,start)
        else:
            result = safe_reduce(args,env,canary,runtime,auth,roster)
    env.prev.write(args.output,result)


if __name__=="__main__":
    main()
