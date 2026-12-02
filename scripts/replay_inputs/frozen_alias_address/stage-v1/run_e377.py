"""Exact inherited ancestry, generated development source and one GPU canary."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys
from time import monotonic

import numpy as np

from replay_scope_e377 import domain_roles
from source_e377 import (array_pin, glossary_controls, literal_role, project_development,
                         require, row_digests, write_json)

HERE = Path(__file__).resolve().parent
STUDY = "kam-e377-generated-frozen-alias-readability-v1"
PROTOCOL = "7ab8beccf9f6bc65a83c718766dcecd4bd9c0575be59958d47915444188b9894"
E364_STAGE = "b6e15c6a8a9d8eaea89cc2c870a61375ad97a3a3ac3bac0fb2fba641dd967d42"
E364_AGGREGATE = "98de853cb110e4f4874f9808b9e3d8f2fa11f4046e91bc7119ca891678b71f4d"
E377_MAX_B64_FORWARDS = 630
MAX_BYTES = 6*1024**3
MAX_APP_SECONDS = 650
MAX_PROJECTED_SECONDS = 520
HEX = re.compile(r"[0-9a-f]{64}\Z")


def file_pin(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024**2),b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path, pin):
    require(bool(HEX.fullmatch(pin)) and path.is_file() and not path.is_symlink()
            and file_pin(path)==pin, "E377_bound_file_digest")


def verify_tree(folder, manifest, pin):
    verify_file(folder/manifest,pin)
    seen = set()
    for line in (folder/manifest).read_text().splitlines():
        sha,name = line.split(maxsplit=1)
        require(name not in seen and (folder/name).resolve().is_relative_to(folder.resolve()),
                "E377_manifest_path_scope")
        verify_file(folder/name,sha)
        seen.add(name)
    return seen


def read(path,pin):
    verify_file(path,pin)
    result = json.loads(path.read_text())
    require(type(result) is dict, "E377_receipt_shape")
    return result


def ancestry(args):
    require(verify_tree(HERE,"E377_STAGE.sha256",args.stage_pin).issuperset({
        "PROSPECTIVE_E377.md","replay_scope_e377.py","source_e377.py","run_e377.py","capture_e377.py","probe_e377.py","development_e377.py"}),
            "E377_stage_manifest_closure")
    verify_file(HERE/"PROSPECTIVE_E377.md",PROTOCOL)
    path = args.e364_stage.resolve()
    require(verify_tree(path,"E364_STAGE.sha256",E364_STAGE).issuperset({
        "run_e364.py","metrics_e364.py","source_e364.py","intervention_e364.py"}),
            "E377_E364_manifest_closure")
    sys.path.insert(0,str(path))
    parent = importlib.import_module("run_e364")
    require(Path(parent.__file__).resolve()==path/"run_e364.py", "E377_import_shadowed")
    from types import SimpleNamespace
    old_args = SimpleNamespace(**vars(args))
    old_args.stage_pin = E364_STAGE
    env = parent.import_ancestors(old_args)
    e364 = read(args.e364_result,E364_AGGREGATE)
    terminals = e364["terminal_receipt_sha256"]
    require(e364["study"]==parent.STUDY and e364["stage_manifest_sha256"]==E364_STAGE
            and e364["protocol_sha256"]==parent.PROTOCOL and e364["source_sha256"]==parent.SOURCE
            and e364["exact_completed_cells"]==len(parent.ROSTER)==20 and e364["parent_held_touched"] is False
            and e364["no_rows_logits_operands_or_weights_exported"] is True
            and e364["decisions"]["early_oracle_address_rescue"] is True
            and type(terminals) is list and len(terminals)==len(set(terminals))==20
            and all(HEX.fullmatch(s) for s in terminals)
            and e364["parent_E332_authorization_sha256"]==env.prev.PARENT_E332_AUTHORIZATION
            and e364["E357_aggregate_sha256"]==parent.PARENT_E357_RESULT
            and e364["E357_stage_manifest_sha256"]==parent.PARENT_E357_STAGE
            and e364["E322_stage_manifest_sha256"]==parent.PARENT_E322_STAGE,
            "E377_wrong_parent_causal_result_or_complete_roster")
    return parent,env,e364


def parent_pins(args, parent, env):
    return {"E377_stage_sha256":args.stage_pin, "E377_prospective_sha256":PROTOCOL,
            "E364_stage_sha256":E364_STAGE, "E364_aggregate_sha256":E364_AGGREGATE,
            "E357_stage_sha256":parent.PARENT_E357_STAGE, "E357_aggregate_sha256":parent.PARENT_E357_RESULT,
            "E322_stage_sha256":parent.PARENT_E322_STAGE,
            "E332_authorization_sha256":env.prev.PARENT_E332_AUTHORIZATION}


def read_development_refs(env,e364):
    # Use public generated development/calibration seeds. Do not invoke any inherited held role.
    cfg,grammar = env.p["e322"]["data"],env.source.grammar
    e301_x = grammar.panel(env.p,"dev",48)[0]
    edges = domain_roles()["final_literal"]  # Existing E322 *development* identities.
    ordered = np.repeat(env.source.directed(edges), cfg["dev_repeats"], axis=0)
    gen = grammar.rng(cfg["dev_seed"],cfg["dev_order_phase"],48)
    e322_x,e322_y = grammar.materialize(env.p,gen.permutation(ordered),
                                      cfg["dev_seed"],cfg["dev_wire_phase"],48)
    grammar.parse(e322_x,e322_y)
    e332_module = importlib.import_module("margins_e332")
    where = Path(env.e332.__file__).resolve().parent
    require(Path(e332_module.__file__).resolve()==where/"margins_e332.py", "E377_E332_source_import_shadowed")
    e332 = e332_module.build_views(e322_x,e322_y,ordinary=True)
    roles = {"E301_development":row_digests(e301_x),"E322_development":row_digests(e322_x),
             "E332_development_variants":set().union(*(row_digests(x) for x in e332.wires.values()))}
    prev = env.prev
    pairs = np.repeat(env.source.directed(edges),16,axis=0)
    e357_order = grammar.rng(prev.DATA_SEED,prev.ORDER_PHASE,48).permutation(pairs)
    e357_x,e357_y = grammar.materialize(env.p,e357_order,prev.DATA_SEED,prev.WIRE_PHASE,48)
    grammar.parse(e357_x,e357_y)
    e357 = prev.make_panel(e357_x,e357_y,env.geo,official=True)
    require(dict(zip(("original","swapped","sham_original","sham_swapped"),
                     map(prev._panel_pin,e357.wires),strict=True))==env.result["source"]["new_carrier_sha256"],
            "E377_E357_development_carrier_did_not_reproduce")
    roles["E357_development_variants"] = set().union(*(row_digests(x) for x in e357.wires))
    ancestor = e364["source"]["predecessor_generated_development_unique_rows_by_study"]
    require({k:len(v) for k,v in roles.items()}==ancestor,
            "E377_readily_reconstructible_prior_development_count_changed")

    source364 = importlib.import_module("source_e364")
    n,order,wire = source364.ROLES["calibration"]
    pairs = np.repeat(env.source.directed(edges),n,axis=0)
    ordered = grammar.rng(source364.SEED,order,48).permutation(pairs)
    e364_x,e364_y = grammar.materialize(env.p,ordered,source364.SEED,wire,48)
    current,_ = source364.make_panel(e364_x,e364_y,grammar)
    prior_cal = e364["source"]["roles"]["calibration"]
    require(source364.pin(current.wires)==prior_cal["stock_wire_sha256"]
            and source364.pin(current.quiet_wires)==prior_cal["additional_quiet_wire_sha256"],
            "E377_E364_calibration_carrier_did_not_reproduce")
    roles["E364_calibration_variants"] = row_digests(current.wires)|row_digests(current.quiet_wires)
    return roles


def roster_receipt(args, parent, env, e364):
    _,roster = parent.prior_authority(args,env)
    require(tuple((r["seed"],r["family"]) for r in roster)==parent.ROSTER
            and all(r["objective"]=="true-address" for r in roster)
            and len({r["slot"] for r in roster})==len({r["final_file_sha256"] for r in roster})
            ==len({r["final_tensor_sha256"] for r in roster})==20,
            "E377_signed_parent_checkpoint_roster_disagrees")
    commitment = hashlib.sha256(json.dumps(roster,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return {"study":STUDY,"status":"authenticated_20_parent_checkpoint_identities",
            "parents":parent_pins(args,parent,env),"counts":{"cells":20,"families":4,"seeds":5},
            "age":2048,"objective":"true-address","authority_roster_sha256":commitment,
            "E364_ordered_terminal_receipt_commitment_sha256":
                hashlib.sha256("".join(e364["terminal_receipt_sha256"]).encode()).hexdigest(),
            "opened_model_weights":False,"old_or_new_held_role_opened":False}


def canary(args,parent,env,device):
    import torch
    from capture_e377 import bits_equal, canary_inputs, capture, causal_checks, stock_output

    old = env.cfg.old
    runtime = old.runtime(env.p,device)
    start = monotonic()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    plain = literal_role("canary")
    gloss = glossary_controls(plain)
    x,variants,(target,sham) = canary_inputs(old,device,plain,gloss)
    abstain = torch.full_like(target,-1)
    lanes = {}
    for family in parent.FAMILIES:
        model = old.make(env.p,parent.SEEDS[0],family,device).eval().requires_grad_(False)
        before = env.base.parameter_pin(model)
        untouched = stock_output(old,model,x)
        a = capture(old,env.base,model,x)
        b = capture(old,env.base,model,x)
        c = capture(old,env.base,model,x,abstain)
        t = capture(old,env.base,model,x,target)
        mixed_mask = torch.arange(64,device=x.device)%2==0
        mixed = capture(old,env.base,model,x,torch.where(mixed_mask,target,abstain))
        s = capture(old,env.base,model,x,sham)
        review = causal_checks(a,[capture(old,env.base,model,v) for v in variants])
        qk_unchanged = all(bits_equal(left,right) for comparison in (b,c,t,s,mixed)
                           for L,R in zip(a.projections,comparison.projections,strict=True)
                           for left,right in zip(L,R,strict=True))
        blind = a.blind_operands()
        check = {
            "untapped_tapped_and_repeat_logits_raw_exact":
                bits_equal(untouched,a.output) and bits_equal(a.output,b.output),
            "all_abstain_is_stock_raw_exact":bits_equal(a.output,c.output),
            "all_interventions_preserve_native_q_and_candidate_k":qk_unchanged,
            "true_sham_and_abstain_read_patches_verified":all(o.selected_native_v for o in (c,t,s,mixed)),
            "mixed_abstain_rows_match_stock_active_rows_match_exact_gather":
                bits_equal(mixed.output[~mixed_mask],a.output[~mixed_mask])
                and bits_equal(mixed.output[mixed_mask],t.output[mixed_mask]),
            "true_and_sham_change_at_least_one_output":not bits_equal(t.output,s.output),
            "both_blocks_finite_frozen_blind_operand_shapes":
                all(q.shape==(64,8) and k.shape==(64,6,8) and np.isfinite(q).all() and np.isfinite(k).all()
                    for q,k in blind),
            "parameters_raw_exact":before==env.base.parameter_pin(model),
            **review,
        }
        require(all(all(v) if type(v) is list else bool(v) for v in check.values()),
                f"E377_generated_causal_operator_canary_failed:{family}:{check}")
        timings = {}
        if device == "cuda":
            # Both native and changed rows run the stock kernel before the read replacement.
            for name, fn in (
                ("capture_with_fp64_host_readout",lambda:capture(old,env.base,model,x).blind_operands()),
                ("nativeV_exact_edit_with_host_logits",lambda:capture(old,env.base,model,x,target).output.float().cpu()),
            ):
                timer = []
                for _ in range(3):
                    _,clocks = old.measure(device,lambda:[fn() for _ in range(4)])
                    require(parent.measured_clock(clocks),"E377_canary_clock_invalid")
                    timer.append({k:v/4 for k,v in clocks.items()})
                timings[name] = timer
        lanes[family] = {"checks":check,"per_B64_physical_timing_s":timings}
    from probe_e377 import fixture as probe_fixture, resource_fixture
    probe_start = monotonic()
    probe_audit = probe_fixture()
    synthetic_probe_fixture_wall = monotonic()-probe_start
    probe_resource = resource_fixture()
    memory = old.peak(device)
    max_wall = max((trial["wall_seconds"] for lane in lanes.values()
                    for method in lane["per_B64_physical_timing_s"].values() for trial in method),default=None)
    projected = None if max_wall is None else 630*max_wall + 40 + 2*probe_resource["all_four_designs_wall_s"]
    elapsed = monotonic()-start
    require(device=="cpu" or (parent.memory_ok(memory) and elapsed<MAX_APP_SECONDS
            and projected<=MAX_PROJECTED_SECONDS), "E377_generated_application_memory_or_projection_gate")
    return {"study":STUDY,"status":"generated_operator_and_source_canary_passed",
            "runtime":runtime,"parents":parent_pins(args,parent,env),"architecture_lanes":lanes,
            "generated_seed":377199,"generated_B64_shape":[64,48],
            "generated_carrier_sha256":array_pin(plain.wire),"generated_checkpoint_only":True,
            "no_trained_checkpoint_or_held_role_opened":True,
            "synthetic_probe_fixture":probe_audit,"synthetic_probe_fixture_wall_s":synthetic_probe_fixture_wall,
            "shape_matched_cpu_probe_resource_fixture":probe_resource,
            "memory":memory,"elapsed_application_s":elapsed,
            "conservative_native_forward_equivalent_count":E377_MAX_B64_FORWARDS,
            "max_measured_B64_wall_s":max_wall,"projected_cell_wall_s":projected,
            "projection_scope":"630 registered forwards, slowest warmed phase, 40s setup and two times shape-matched four-class CPU fitting stress. No quality or held release.",
            "developer_operational_canary":device=="cuda"}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("source","roster","canary","cpu-fixture","dev-cell","dev-reduce","cpu-development-fixture"))
    for name in ("e364-stage","e357-stage","e332-stage","e364-result","e357-result","output"):
        cli.add_argument(f"--{name}",required=True,type=Path)
    cli.add_argument("--stage-pin",required=True)
    cli.add_argument("--e332-result",type=Path)
    cli.add_argument("--e332-authorization",type=Path)
    for name in ("fits","source","canary","cells"):
        cli.add_argument(f"--{name}",type=Path)
    cli.add_argument("--source-pin")
    cli.add_argument("--canary-pin")
    cli.add_argument("--cell",type=int)
    args = cli.parse_args()
    p,e,r = ancestry(args)
    if args.mode=="source":
        project_development(args.output,parent_pins(args,p,e),read_development_refs(e,r))
    elif args.mode=="roster":
        require(args.e332_result is not None and args.e332_authorization is not None,"E377_roster_missing_owner_locks")
        write_json(args.output,roster_receipt(args,p,e,r))
    elif args.mode in ("canary","cpu-fixture"):
        write_json(args.output,canary(args,p,e,"cpu" if args.mode=="cpu-fixture" else "cuda"))
    elif args.mode=="dev-reduce":
        dev_reduce(args,p,e,r)
    else:
        dev_cell(args,p,e,r,args.mode=="cpu-development-fixture")


def validate_source(args,parent,env):
    require(args.source is not None and args.source_pin is not None and args.source.is_dir(),
            "E377_no_bound_new_development_source")
    source = read(args.source/"source.safe.json",args.source_pin)
    require(source["study"]==STUDY and source["status"]=="development_source_projected"
            and source["parent_source"]==parent_pins(args,parent,env)
            and source["reader_and_scorer_physically_separate"] is True
            and source["old_held_role_materialized"] is False
            and source["final_role_materialized"] is False
            and all(source["symbolic_source_oracle_independently_exact"].values()),
            "E377_development_source_not_admitted")
    return source


def validate_canary(args,parent,env):
    require(args.canary is not None and args.canary_pin is not None,"E377_no_bound_physical_canary")
    receipt = read(args.canary,args.canary_pin)
    require(receipt["study"]==STUDY and receipt["status"]=="generated_operator_and_source_canary_passed"
            and receipt["parents"]==parent_pins(args,parent,env)
            and set(receipt["architecture_lanes"])==set(parent.FAMILIES)
            and all(all(all(v) if type(v) is list else bool(v) for v in row["checks"].values())
                    for row in receipt["architecture_lanes"].values())
            and receipt["generated_checkpoint_only"] is True
            and receipt["no_trained_checkpoint_or_held_role_opened"] is True
            and receipt["developer_operational_canary"] is True
            and parent.memory_ok(receipt["memory"]) and receipt["projected_cell_wall_s"]<=MAX_PROJECTED_SECONDS,
            "E377_immutable_physical_L4_canary_not_admitted")
    return receipt


def dev_cell(args,parent,env,e364,fixture):
    import torch
    from development_e377 import score_fit_and_calibration
    from probe_e377 import ProbeConvergenceError

    start = monotonic()
    source = validate_source(args,parent,env)
    old = env.cfg.old
    if fixture:
        require(args.fits is None and args.cell is None and args.canary is None
                and args.e332_authorization is None and args.e332_result is None,
                "E377_generated_fixture_cannot_attach_parent_weights")
        device = "cpu"
        family,seed = parent.FAMILIES[0],parent.SEEDS[0]
        runtime = old.runtime(env.p,device)
        model = old.make(env.p,seed,family,device).eval().requires_grad_(False)
        native_pin = None
        authority_commit = None
    else:
        require(args.e332_authorization is not None and args.e332_result is not None
                and args.fits is not None and args.cell is not None and 0<=args.cell<20,
                "E377_no_exact_owner_checkpoint_location_and_authority")
        device = "cuda"
        can = validate_canary(args,parent,env)
        authority_commit = roster_receipt(args,parent,env,e364)["authority_roster_sha256"]
        _, roster=parent.prior_authority(args,env)
        record = roster[args.cell]
        family,seed = record["family"],record["seed"]
        runtime = old.runtime(env.p,device)
        require(runtime==can["runtime"],"E377_development_GPU_runtime_differs_from_canary")
        torch.cuda.reset_peak_memory_stats()
        model = parent.load_parent(env,args,record)
        native_pin = record["final_tensor_sha256"]
    args.output.mkdir(mode=0o700)
    status = "fresh_initialization_development_fixture_complete" if fixture else "development_complete"
    try:
        results = score_fit_and_calibration(old,env.base,model,device,args.source,source,args.output/"coefficients")
    except ProbeConvergenceError as error:
        if fixture:
            raise
        status="development_incomplete_optimizer_gate"
        results={"failed_grid":error.summary,"memory":old.peak(device),
                 "final_wire_materialized":False,"old_ancestor_held_touched":False,
                 "parameters_raw_exact":env.base.parameter_pin(model)==native_pin}
    full_elapsed = monotonic()-start
    require(fixture or (parent.memory_ok(results["memory"]) and full_elapsed<MAX_APP_SECONDS),
            "E377_actual_development_resource_cap")
    row = {"study":STUDY,"status":status,
            "seed":seed,"family":family,"logical_cell":args.cell,
            "runtime":runtime,"physical_canary_sha256":args.canary_pin,"source_receipt_sha256":args.source_pin,
            "ancestor_checkpoint_tensor_sha256":native_pin,
            "authorized_roster_sha256":authority_commit,"parents":parent_pins(args,parent,env),
            "whole_cell_application_s":full_elapsed,"results":results,
            "checkpoint_bytes_logits_operands_or_positions_exported":False}
    write_json(args.output/"cell.safe.json",row)


def dev_reduce(args,parent,env,e364):
    from development_e377 import calibration_gate, private_array
    from probe_e377 import KINDS
    require(args.e332_result is not None and args.e332_authorization is not None and args.cells is not None,
            "E377_calibration_reducer_missing_owner_custody_paths")
    validate_source(args,parent,env)
    canary = validate_canary(args,parent,env)
    pinned = roster_receipt(args,parent,env,e364)["authority_roster_sha256"]
    _,roster=parent.prior_authority(args,env)
    paths = tuple(args.cells/f"cell-{i:02d}"/"cell.safe.json" for i in range(20))
    require({d.name for d in args.cells.iterdir()}=={f"cell-{i:02d}" for i in range(20)},
            "E377_calibration_cells_directory_must_match_exact_grid")
    rows, terminal_hashes=[],[]
    for i,(path,record) in enumerate(zip(paths,roster,strict=True)):
        parent.own_file(path)
        pin = file_pin(path)
        row = read(path,pin)
        require(row["study"]==STUDY and row["logical_cell"]==i
                and row["parents"]==parent_pins(args,parent,env)
                and row["physical_canary_sha256"]==args.canary_pin
                and row["source_receipt_sha256"]==args.source_pin and row["runtime"]==canary["runtime"]
                and row["authorized_roster_sha256"]==pinned
                and row["ancestor_checkpoint_tensor_sha256"]==record["final_tensor_sha256"]
                and row["checkpoint_bytes_logits_operands_or_positions_exported"] is False,
                "E377_calibration_terminal_binding_failure")
        directory = path.parent/"coefficients"
        require({x.name for x in directory.iterdir()}=={f"{kind}.npy" for kind in KINDS},
                "E377_calibration_coefficient_directory_not_exact")
        for kind in KINDS:
            expected = row["results"]["address_calibration"][kind]
            coef=private_array(directory/f"{kind}.npy",expected["coefficients_array_sha256"])
            require(coef.dtype==np.float64 and coef.shape==(48 if kind=="query_only" else 64,)
                    and np.isfinite(coef).all(),"E377_sealed_coefficient_shape_or_finiteness")
        rows.append(row)
        terminal_hashes.append(pin)
    result = calibration_gate(rows,parent.ROSTER)
    result.update({"study":STUDY,"source_receipt_sha256":args.source_pin,
                   "physical_canary_sha256":args.canary_pin,"parents":parent_pins(args,parent,env),
                   "canonical_development_cells_sha256":terminal_hashes,
                   "owner_checkpoint_authority_sha256":pinned,
                   "no_model_parameters_coefficients_logits_or_rows_in_output":True,
                   "final_scope":"Separate authorization and runner required even if development gate passes."})
    write_json(args.output,result)


if __name__=="__main__":
    main()
