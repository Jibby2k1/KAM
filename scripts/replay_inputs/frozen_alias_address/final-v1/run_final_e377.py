"""Authenticate frozen E377 development, then qualify, infer and grade a new final panel."""
import argparse
import re
import sys
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
BASE_STAGE="f7e6ee3081c55fb06d28f60367937318c26de5d90d7881a9f0d5189b62758891"
DEV_AGG="bb0ce347e253116bbb4cec97ab94a14fcc2fe609c9c274aada1d902f80aeebbd"
DEV_SRC="2d51b6fd7956fcb1d0c3e5e7a4bc6658b70ff854991cba5415aadf2a6677368b"
CANARY="69f36c61988a4a3c7cdec9a04d42e7e6a7802902306471f35e516c8798ac9b1a"
AUTHORITY="d4221a4cfe581cf7e3e69b564f2f7aba81fc18b5209d9557e5a976313f061797"
STUDY="kam-e377-frozen-readability-final-v1"
HEX=re.compile(r"[0-9a-f]{64}\Z")
PRIVATE_LIMIT=16*1024*1024


def boot(args):
    # The shell verifies the archive; do not import an unsealed development tree.
    from hashlib import sha256
    own=lambda path,pin:path.is_file() and not path.is_symlink() and sha256(path.read_bytes()).hexdigest()==pin
    if not own(args.dev_stage/"E377_STAGE.sha256",BASE_STAGE):
        raise ValueError("E377F_exact_frozen_development_stage_changed")
    for line in (args.dev_stage/"E377_STAGE.sha256").read_text().splitlines():
        pin,name=line.split(maxsplit=1)
        path=args.dev_stage/name
        if not path.resolve().is_relative_to(args.dev_stage.resolve()) or not own(path,pin):
            raise ValueError("E377F_frozen_development_stage_file_changed")
    sys.path.insert(0,str(args.dev_stage.resolve()))
    import run_e377 as dev
    if Path(dev.__file__).resolve()!=args.dev_stage.resolve()/"run_e377.py":
        raise ValueError("E377F_import_shadowed")
    files=dev.verify_tree(HERE,"E377_FINAL_STAGE.sha256",args.final_pin)
    if files!={"E377_FINAL_PROTOCOL.md","run_final_e377.py","final_source_e377.py","final_score_e377.py",
                "final_grade_e377.py","fixture_final_e377.py","launch_final_e377.sh","e377_final_cells.sbatch"}:
        raise ValueError("E377F_final_stage_exact_closure")
    dargs=SimpleNamespace(**vars(args))
    dargs.stage_pin=BASE_STAGE
    dargs.source=args.dev_source
    dargs.source_pin=DEV_SRC
    dargs.canary_pin=CANARY
    parent,env,e364=dev.ancestry(dargs)
    source=dev.validate_source(dargs,parent,env)
    canary=dev.validate_canary(dargs,parent,env)
    pinned=dev.roster_receipt(dargs,parent,env,e364)["authority_roster_sha256"]
    _,roster=parent.prior_authority(dargs,env)
    if pinned!=AUTHORITY:
        raise ValueError("E377F_exact_parent_authority_changed")
    dev_agg=dev.read(args.dev_aggregate,DEV_AGG)
    if not (dev_agg["all_20_cells_complete"] is True
            and dev_agg["native_value_calibration_gate_passed"] is True and dev_agg["passing_seed_count"]==5
            and dev_agg["total_complete_context_trials"]==2880 and dev_agg["final_materialization_authorized"] is False
            and dev_agg["no_model_parameters_coefficients_logits_or_rows_in_output"] is True
            and dev_agg["parents"]==dev.parent_pins(dargs,parent,env)
            and dev_agg["source_receipt_sha256"]==DEV_SRC and dev_agg["physical_canary_sha256"]==CANARY
            and dev_agg["owner_checkpoint_authority_sha256"]==AUTHORITY
            and len(set(dev_agg["canonical_development_cells_sha256"]))==20
            and all(HEX.fullmatch(p) for p in dev_agg["canonical_development_cells_sha256"])):
        raise ValueError("E377F_exact_complete_development_reducer_not_admitted")
    bindings={"study":STUDY,"final_stage_sha256":args.final_pin,"development_stage_sha256":BASE_STAGE,
              "development_aggregate_sha256":DEV_AGG,"development_source_sha256":DEV_SRC,
              "physical_canary_sha256":CANARY,"owner_checkpoint_authority_sha256":AUTHORITY}
    return SimpleNamespace(args=args,dargs=dargs,dev=dev,parent=parent,env=env,e364=e364,
                           source=source,canary=canary,agg=dev_agg,roster=roster,bindings=bindings)


def coefficient_lock(ctx,i):
    import numpy as np
    from development_e377 import private_array
    from probe_e377 import GRAD_NORM_MAX, KINDS, LAMBDAS
    from source_e377 import require

    args,dev,parent=ctx.args,ctx.dev,ctx.parent
    directory=args.dev_cells/f"cell-{i:02d}"
    path=directory/"cell.safe.json"
    parent.own_file(path)
    receipt=dev.read(path,ctx.agg["canonical_development_cells_sha256"][i])
    record=ctx.roster[i]
    require(receipt["study"]==dev.STUDY and receipt["status"]=="development_complete"
            and receipt["logical_cell"]==i and receipt["seed"]==record["seed"] and receipt["family"]==record["family"]
            and receipt["ancestor_checkpoint_tensor_sha256"]==record["final_tensor_sha256"]
            and receipt["checkpoint_bytes_logits_operands_or_positions_exported"] is False
            and receipt["parents"]==ctx.agg["parents"] and receipt["authorized_roster_sha256"]==AUTHORITY
            and receipt["source_receipt_sha256"]==DEV_SRC and receipt["physical_canary_sha256"]==CANARY
            and receipt["runtime"]==ctx.canary["runtime"]
            and receipt["results"]["ancestor_parameters_raw_exact"] is True
            and receipt["results"]["final_wire_materialized"] is False,
            "E377F_development_terminal_chain_drift")
    coefficients={}
    pins={}
    folder=directory/"coefficients"
    require({f.name for f in folder.iterdir()}=={f"{k}.npy" for k in KINDS},"E377F_wrong_four_probe_files")
    for arm in KINDS:
        learned=receipt["results"]["address_calibration"][arm]
        grid=learned["ridge_grid"]
        require(tuple(x["ridge"] for x in grid)==LAMBDAS
                and all(x["gradient_l2"]<=GRAD_NORM_MAX and x["gradient_l2"]>=0 and
                        x["LBFGS_iterations"]<=250 and x["LBFGS_iterations"]>=0 and
                        np.isfinite(x["calibration_address_nll"]) for x in grid)
                and learned["regularizer_choice"]==min(grid,key=lambda x:(x["calibration_address_nll"],-x["ridge"]))["ridge"],
                "E377F_frozen_regularizer_or_gradient_gate_changed")
        semantic=learned["coefficients_array_sha256"]
        f=folder/f"{arm}.npy"
        value=private_array(f,semantic)
        require(value.shape==(48 if arm=="query_only" else 64,) and value.dtype==np.float64
                and np.isfinite(value).all(),"E377F_wrong_frozen_probe_shape_or_finite")
        coefficients[arm]=value
        pins[arm]={"file_sha256":dev.file_pin(f),"array_sha256":semantic,
                   "selected_regularizer":learned["regularizer_choice"]}
    return receipt,coefficients,pins


def authorize(ctx):
    from development_e377 import calibration_gate
    from source_e377 import require,write_json
    args=ctx.args
    require({d.name for d in args.dev_cells.iterdir()}=={f"cell-{i:02d}" for i in range(20)},
            "E377F_all_20_exact_development_cell_paths_required")
    reads=[]
    ids=[]
    for i,record in enumerate(ctx.roster):
        receipt,_,coefficients=coefficient_lock(ctx,i)
        reads.append(receipt)
        directory=args.fits/f"cell-{record['slot']:02d}"
        origin=ctx.dev.read(directory/"receipt.json",record["E322_receipt_sha256"])
        checkpoint=origin["trajectory"][-1]
        require(origin["terminal_status"]=="complete" and origin["held_wires_constructed"] is False
                and (origin["cell"],origin["seed"],origin["arm"],origin["objective"])==
                (record["slot"],record["seed"],record["family"],"true-address")
                and checkpoint["age"]==2048 and checkpoint["checkpoint_file"]=="checkpoint-2048.pt"
                and checkpoint["checkpoint_sha256"]==record["final_file_sha256"]
                and checkpoint["tensors_sha256"]==record["final_tensor_sha256"],
                "E377F_authorize_missing_original_exact_checkpoint_receipt")
        ctx.dev.verify_file(directory/"checkpoint-2048.pt",record["final_file_sha256"])
        ids.append({"logical_cell":i,"seed":record["seed"],"family":record["family"],"owner_original_slot":record["slot"],
                    "original_E322_checkpoint_tensor_sha256":record["final_tensor_sha256"],
                    "original_E322_checkpoint_file_sha256":record["final_file_sha256"],
                    "development_cell_receipt_sha256":ctx.agg["canonical_development_cells_sha256"][i],
                    "frozen_probe_bindings":coefficients})
    checked=calibration_gate(reads,ctx.parent.ROSTER)
    require(all(ctx.agg[k]==v for k,v in checked.items()) and checked["native_value_calibration_gate_passed"] is True,
            "E377F_independent_pooled_development_gate_failed")
    record={**ctx.bindings,"permission":"materialize_only_registered_E377_final_generated",
            "all_20_development_seals_verified":True,"calibration_gate_passed":True,
            "exact_ordered_cells":ids,"original_checkpoint_files_hash_only":True,
            "weights_deserialized_before_source":False,"old_E301_or_E322_held_authorized":False,
            "phase_use":"local/owner generated only"}
    write_json(args.output,record)


def release(ctx):
    from source_e377 import require

    args=ctx.args
    ctx.parent.own_file(args.release)
    record=ctx.dev.read(args.release,args.release_pin)
    cells=record["exact_ordered_cells"]
    require(all(record[k]==v for k,v in ctx.bindings.items())
            and record["calibration_gate_passed"] is True and record["all_20_development_seals_verified"] is True
            and record["permission"]=="materialize_only_registered_E377_final_generated"
            and record["old_E301_or_E322_held_authorized"] is False
            and record["weights_deserialized_before_source"] is False
            and record["original_checkpoint_files_hash_only"] is True and len(cells)==20,
            "E377F_no_exact_separately_issued_source_authority")
    for i,((seed,family),el,origin) in enumerate(zip(ctx.parent.ROSTER,cells,ctx.roster,strict=True)):
        require((el["logical_cell"],el["seed"],el["family"])==(i,seed,family)
                and el["owner_original_slot"]==origin["slot"]
                and el["original_E322_checkpoint_tensor_sha256"]==origin["final_tensor_sha256"]
                and el["original_E322_checkpoint_file_sha256"]==origin["final_file_sha256"]
                and el["development_cell_receipt_sha256"]==ctx.agg["canonical_development_cells_sha256"][i],
                "E377F_release_cell_order_or_original_weights_drift")
    return record


def create_source(ctx):
    from final_source_e377 import project_final

    from development_e377 import calibration_gate
    from source_e377 import require

    auth=release(ctx)
    fitted=[]
    for i,cell in enumerate(auth["exact_ordered_cells"]):
        receipt,_,pins=coefficient_lock(ctx,i)
        require(pins==cell["frozen_probe_bindings"],"E377F_send_back_changed_coefficient_before_source")
        fitted.append(receipt)
    checked=calibration_gate(fitted,ctx.parent.ROSTER)
    require(checked["native_value_calibration_gate_passed"] is True
            and all(ctx.agg[k]==v for k,v in checked.items()),"E377F_pre_source_all_20_gate_recheck")
    references=ctx.dev.read_development_refs(ctx.env,ctx.e364)
    project_final(ctx.args.output,auth,{**ctx.bindings,"release_sha256":ctx.args.release_pin,
                                          "study":"kam-e377-final-source-v1"},
                  ctx.args.dev_source,ctx.source,references)


def source_locked(ctx):
    from final_source_e377 import LENGTHS,ROLES
    from source_e377 import require

    args=ctx.args
    source=ctx.dev.read(args.source/"source-final.safe.json",args.source_pin)
    require(source["study"]=="kam-e377-final-source-v1"
            and source["status"]=="exact_registered_final_source_qualified"
            and all(source[k]==v for k,v in ctx.bindings.items() if k!="study")
            and source["release_sha256"]==args.release_pin
            and source["E301_or_E322_held_opened_or_rebuilt"] is False
            and source["symbolic_literal_and_glossary_oracles_exact"] is True
            and source["literal_equality_misses_both_gloss_forms_every_row"] is True
            and source["blind_reader_oracle_actions_and_scorer_physically_separate"] is True
            and source["components"]==12 and source["public_old_rounds_used"]==[7,8]
            and set(source["roles"])==set(ROLES)
            and all(source["roles"][r]["base_contexts"]==n and source["roles"][r]["B64"]==n//4 for r,n in LENGTHS.items())
            and all(v==0 for item in source["development_source_overlap_and_prior_nonheld_counts"].values() for v in item.values())
            and all(v==0 for v in source["pairwise_final_carrier_overlap"].values()),
            "E377F_unadmitted_exact_final_carrier_source")
    return source


def infer(ctx):
    import torch
    from final_score_e377 import BLIND,ORACLE,run_blind,run_oracles,write_npz
    from source_e377 import require,write_json

    args,parent,env,dev=ctx.args,ctx.parent,ctx.env,ctx.dev
    auth=release(ctx)
    source=source_locked(ctx)
    i=args.cell
    require(type(i) is int and 0<=i<20,"E377F_worker_slot_outside_fixed_20")
    issued=auth["exact_ordered_cells"][i]
    _,coefficients,pins=coefficient_lock(ctx,i)
    require(pins==issued["frozen_probe_bindings"],"E377F_frozen_checkpoint_coefficients_drift_after_release")
    begin=monotonic()
    old=env.cfg.old
    device="cuda"
    runtime=old.runtime(env.p,device)
    require(runtime==ctx.canary["runtime"],"E377F_inference_runtime_differs_from_generated_canary")
    torch.cuda.reset_peak_memory_stats()
    model=parent.load_parent(env,args,ctx.roster[i])
    metadata={**ctx.bindings,"logical_cell":i,"seed":issued["seed"],"family":issued["family"],"runtime":runtime,
              "development_terminal_sha256":issued["development_cell_receipt_sha256"],
              "original_E322_checkpoint_tensor_sha256":issued["original_E322_checkpoint_tensor_sha256"],
              "authorization_sha256":args.release_pin,"qualified_source_sha256":args.source_pin}
    args.output.mkdir(mode=0o700)
    raw,layers,audit=run_blind(old,env.base,model,args.source,source,coefficients,device)
    require(audit["blind_forwards"]==288,"E377F_preserve_fixed_forward_budget_blind")
    blind_file=args.output/BLIND
    write_npz(blind_file,raw)
    require(blind_file.stat().st_size<=PRIVATE_LIMIT,"E377F_blind_private_score_budget_bytes")
    blind_seal=args.output/"blind-score-seal.safe.json"
    write_json(blind_seal,{**metadata,"status":"sealed_without_oracle_or_scorer_labels","score_file_sha256":dev.file_pin(blind_file),
                           "registered_blind_audit":audit})
    parent.own_file(blind_seal)
    blind_receipt_pin=dev.file_pin(blind_seal)
    actions,audit_oracle=run_oracles(old,env.base,model,args.source,source,device,raw,layers)
    require(audit_oracle["external_action_forwards"]==144 and dev.file_pin(blind_seal)==blind_receipt_pin
            and model is not None and env.base.parameter_pin(model)==issued["original_E322_checkpoint_tensor_sha256"]
            and parent.memory_ok(old.peak(device)) and monotonic()-begin<=650,
            "E377F_external_oracle_exact_budget_new_checkpoint_or_runtime_miss")
    f=args.output/ORACLE
    write_npz(f,actions)
    require(f.stat().st_size<=PRIVATE_LIMIT,"E377F_action_private_score_budget_bytes")
    write_json(args.output/"complete-final-worker.safe.json",{**metadata,"status":"both_final_score_passes_complete",
             "blind_seal_sha256":blind_receipt_pin,"external_native_scores_sha256":dev.file_pin(f),
             "registered_external_action_audit":audit_oracle,"actual_forward_count":432,
             "cumulative_with_development_forward_count":630,"owner_peak":old.peak(device),
             "application_wall_seconds":monotonic()-begin,"original_checkpoint_tensors_unchanged":True,
             "scorer_truth_opened":False,"older_held_access":False})


def verify_worker(ctx,where,issued):
    from final_score_e377 import BLIND,ORACLE
    from source_e377 import require

    args,dev,parent=ctx.args,ctx.dev,ctx.parent
    final=where/"complete-final-worker.safe.json"
    blind=where/"blind-score-seal.safe.json"
    parent.own_file(final)
    parent.own_file(blind)
    terminal=dev.read(final,dev.file_pin(final))
    meta={**ctx.bindings,"logical_cell":issued["logical_cell"],"seed":issued["seed"],"family":issued["family"],
          "runtime":ctx.canary["runtime"],"development_terminal_sha256":issued["development_cell_receipt_sha256"],
          "original_E322_checkpoint_tensor_sha256":issued["original_E322_checkpoint_tensor_sha256"],
          "authorization_sha256":args.release_pin,"qualified_source_sha256":args.source_pin}
    first=dev.read(blind,terminal["blind_seal_sha256"])
    a=first["registered_blind_audit"]
    b=terminal["registered_external_action_audit"]
    require(terminal["status"]=="both_final_score_passes_complete"
            and first["status"]=="sealed_without_oracle_or_scorer_labels"
            and all(first[k]==terminal[k]==value for k,value in meta.items())
            and terminal["scorer_truth_opened"] is False and terminal["older_held_access"] is False
            and terminal["original_checkpoint_tensors_unchanged"] is True and terminal["actual_forward_count"]==432
            and terminal["cumulative_with_development_forward_count"]==630
            and parent.memory_ok(terminal["owner_peak"]) and 0<terminal["application_wall_seconds"]<=650
            and a["blind_forwards"]==288 and a["native_abstain_and_equal_selected_read_raw_exact"] is True
            and a["first_block_header_collision_raw_exact"] is True and a["future_query_key_causal_stop_raw_exact"] is True
            and all(v==[True,True] for v in a["glossary_future_only_key_checks"].values())
            and len(a["glossary_future_only_key_checks"])==2 and b["external_action_forwards"]==144
            and b["all_same_selected_nativeV_output_raw_exact"] is True
            and b["oracle_actions_and_sham_preserve_blind_QK"] is True
            and b["answers_and_scorer_labels_opened"] is False,
            "E377F_incomplete_final_worker_external_role_or_fidelity")
    for path,pin in ((where/BLIND,first["score_file_sha256"]),(where/ORACLE,terminal["external_native_scores_sha256"])):
        parent.own_file(path)
        require(path.stat().st_size<=PRIVATE_LIMIT,"E377F_private_score_budget_before_grade")
        dev.verify_file(path,pin)
    return terminal,dev.file_pin(final)


def grade(ctx):
    from development_e377 import private_array
    from final_grade_e377 import evaluate,reduce
    from final_score_e377 import BLIND,ORACLE,read_npz
    from final_source_e377 import KEYS,LENGTHS,ROLES
    from source_e377 import require,write_json

    args=ctx.args
    auth=release(ctx)
    source=source_locked(ctx)
    require({p.name for p in args.cells.iterdir()}=={f"cell-{i:02d}" for i in range(20)},
            "E377F_final_worker_exact_20_directory")
    paths=[args.cells/f"cell-{i:02d}" for i in range(20)]
    verified=[verify_worker(ctx,path,issued) for path,issued in zip(paths,auth["exact_ordered_cells"],strict=True)]
    # All workers and their exact blind/action files were sealed before this read.
    truth={r:{name:private_array(args.source/"scorer"/r/f"{name}.npy",source["roles"][r]["scorer_array_sha256"][name])
               for name in KEYS[r]} for r in ROLES}
    groups=[]
    collisions=[]
    for path in paths:
        a,b=evaluate(read_npz(path/BLIND,PRIVATE_LIMIT),read_npz(path/ORACLE,PRIVATE_LIMIT),truth,LENGTHS)
        groups.append(a)
        collisions.append(b)
    result=reduce(groups)
    result.update({**ctx.bindings,"status":"complete_separately_sealed_generated_final",
                   "authority_sha256":args.release_pin,"final_source_sha256":args.source_pin,
                   "canonical_final_worker_terminal_sha256":[x[1] for x in verified],
                   "canary_and_owner_probes_exactly_reused":True,
                   "feature_equivalence_summaries_by_canonical_cell":collisions,
                   "worker_scope":{"wall_s":[x[0]["application_wall_seconds"] for x in verified],
                                   "max_reserved_cuda_bytes":max(x[0]["owner_peak"]["reserved_bytes"] for x in verified),
                                   "B64_forwards_per_final_fit":432,
                                   "development_and_final_B64_forwards_per_frozen_model":630},
                   "older_E301_E322_held_access":False,
                   "no_per_case_outputs_coefficients_inputs_or_model_values_in_aggregate":True})
    write_json(args.output,result)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("authorize","source","infer","grade"))
    for name in ("dev-stage","dev-source","dev-aggregate","dev-cells","canary","fits",
                 "e364-stage","e364-result","e357-stage","e357-result","e332-stage","e332-result",
                 "e332-authorization","output"):
        cli.add_argument(f"--{name}",type=Path,required=True)
    cli.add_argument("--final-pin",required=True)
    for name in ("release","source","cells"):
        cli.add_argument(f"--{name}",type=Path)
        if name!="cells":
            cli.add_argument(f"--{name}-pin")
    cli.add_argument("--cell",type=int)
    args=cli.parse_args()
    ctx=boot(args)
    {"authorize":authorize,"source":create_source,"infer":infer,"grade":grade}[args.mode](ctx)


if __name__=="__main__":
    main()
