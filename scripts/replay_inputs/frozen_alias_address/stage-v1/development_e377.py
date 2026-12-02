"""Exact-width development fits. No final wire generator or release operation."""
import math
from time import monotonic

import numpy as np

from capture_e377 import capture
from probe_e377 import (KINDS, exact_collision_ceiling, features_for, fit_readout, raw_dot,
                        summarize_rank, target_classes)
from source_e377 import BATCH, LAYOUT, WIDTH, array_pin, require, write_array, write_json

ROLES = ("probe_fit","calibration")
SIZES = {"probe_fit":360,"calibration":144}
FIELDS = ("target","sham","answer","components","ordinals")


def private_array(path,pin):
    require(path.is_file() and not path.is_symlink() and path.stat().st_mode&0o077==0,
            "E377_unsealed_development_owner_array")
    array = np.load(path,allow_pickle=False)
    require(array_pin(array)==pin,"E377_development_source_array_drift")
    return array


def source_role(root,receipt,role):
    require(role in ROLES,"E377_development_role_outside_selection_scope")
    contract = receipt["generated_role_summary"][role]
    n = SIZES[role]
    require(contract["base_contexts"]==n and contract["rows"]==n*16 and contract["B64"]==n//4,
            "E377_development_roster_shape")
    a = private_array(root/"reader"/f"{role}.npy",contract["reader_wire_sha256"])
    require(a.shape==(n,*LAYOUT,WIDTH) and a.dtype==np.uint8,"E377_blind_reader_wrong_wire_shape")
    return a,contract


def source_sidecar(root,contract,role,field):
    require(role in ROLES and field in FIELDS,"E377_unregistered_scorer_unlock")
    where = root/"scorer"/role/f"{field}.npy"
    value = private_array(where,contract["scorer_array_sha256"][field])
    n = SIZES[role]
    if field in ("components","ordinals"):
        expected = np.repeat(np.arange(n//12),12) if field=="components" else np.tile(np.arange(12),n//12)
        require(value.shape==(n,) and value.dtype==np.dtype("<i2") and np.array_equal(value,expected),
                "E377_scorer_roster_order")
    else:
        require(value.shape==(n,*LAYOUT) and value.dtype==np.uint8,"E377_scorer_wrong_dims")
        if field=="answer":
            require(np.isin(value,(0,1)).all(),"E377_binary_answer_shape")
        else:
            target_classes(value)
    return value


def wire_batch(old,wire,i,device):
    return old.tensor(np.ascontiguousarray(wire[i:i+4].reshape(BATCH,WIDTH)),device)


def capture_panel(old,base,model,wire,device):
    readouts = []
    native_outputs = []
    for i in range(0,len(wire),4):
        x = wire_batch(old,wire,i,device)
        c = capture(old,base,model,x)
        readouts.append(c.blind_operands())
        native_outputs.append(c.output.float().cpu().numpy())
    schema = (len(wire),*LAYOUT)
    layers = tuple(tuple(np.concatenate([v[layer][k] for v in readouts],axis=0)
                                .reshape(*schema,*readouts[0][layer][k].shape[1:]) for k in (0,1))
                   for layer in (0,1))
    return layers,np.concatenate(native_outputs,axis=0).reshape(*schema,2).astype(np.float64)


def binary_metrics(scores,labels):
    require(scores.shape==(*labels.shape,2) and np.isfinite(scores).all()
            and np.isin(labels,(0,1)).all(),"E377_answer_observation_scope")
    margin = (scores[...,1]-scores[...,0])*(2*labels.astype(np.int16)-1)
    correct = margin>0
    return {"rows":int(labels.size),"base_contexts":len(labels),"strict_accuracy":float(correct.mean()),
            "strict_complete_16":float(correct.reshape(len(labels),-1).all(axis=-1).mean()),
            "exact_answer_tie_fraction":float((margin==0).mean()),
            "answer_nll":float(np.logaddexp(0,-margin).mean())}


def hard_panel(old,base,model,wire,positions,device):
    blocks = []
    for i in range(0,len(wire),4):
        x=wire_batch(old,wire,i,device)
        hard=old.tensor(np.ascontiguousarray(positions[i:i+4].reshape(BATCH)),device)
        c=capture(old,base,model,x,hard)
        require(c.selected_native_v,"E377_missing_checked_nativeV_patch")
        blocks.append(c.output.float().cpu().numpy())
    return np.concatenate(blocks,axis=0).reshape(*positions.shape,2).astype(np.float64)


def score_fit_and_calibration(old,base,model,device,source,source_receipt,coeff_directory):
    bindings = {role:source_role(source,source_receipt,role) for role in ROLES}
    runtime_phases = {}
    start = monotonic()
    pin = base.parameter_pin(model)
    layers,outputs = {},{}
    for role,(wire,_) in bindings.items():
        then = monotonic()
        layers[role],outputs[role] = capture_panel(old,base,model,wire,device)
        runtime_phases["blind_capture_"+role] = monotonic()-then

    # This block receives only address supervision and group metadata. It never
    # receives values, token ids, answer-side labels, or the native output.
    targets = {r:target_classes(source_sidecar(source,c,r,"target")) for r,(_,c) in bindings.items()}
    groups = {r:tuple(source_sidecar(source,c,r,n) for n in ("components","ordinals")) for r,(_,c) in bindings.items()}
    cal = "calibration"
    target_cal = targets[cal]
    summary = {"stock_candidate_dot":summarize_rank(raw_dot(*layers[cal][1]),target_cal)}
    summary["first_slot"] = summarize_rank(np.broadcast_to(
        np.array([1.,0.,0.,0.,0.,0.]),(*target_cal.shape,6)),target_cal)
    summary["most_recent"] = summarize_rank(np.broadcast_to(
        np.array([0.,0.,0.,0.,0.,1.]),(*target_cal.shape,6)),target_cal)
    coeff_directory.mkdir(mode=0o700)
    then=monotonic()
    for kind in KINDS:
        a,b = (features_for(kind,layers[r],r,*groups[r]) for r in ROLES)
        readout = fit_readout(a,targets["probe_fit"],b,target_cal)
        value = readout.coefficients
        coeff_path = coeff_directory/f"{kind}.npy"
        write_array(coeff_path,value)
        summary[kind] = {"regularizer_choice":readout.ridge,
                         "ridge_grid":readout.fit_summary,
                         "development_rank":summarize_rank(readout.predict(b),target_cal),
                         "coefficients_array_sha256":array_pin(value),
                         "maximum_calibration_margin_error_upper_bound":
                             readout.differential_margin_bound(b)}
    collision = {str(i):exact_collision_ceiling(*x,target_cal) for i,x in enumerate(layers[cal])}
    first = layers[cal][0]
    require(all(np.array_equal(x[:,:,0].view(np.uint64),x[:,:,1].view(np.uint64)) for x in first),
            "E377_actual_first_block_structural_collision")
    for _,k in layers[cal]:
        require(np.array_equal(k[:,0].view(np.uint64),k[:,1].view(np.uint64)),"E377_actual_SDPA_earlier_keys_query_leak")
    runtime_phases["deterministic_CPU_readout_and_seal"] = monotonic()-then

    # Read the answer sidecar only after the address coefficients are sealed.
    then=monotonic()
    wire,contract = bindings[cal]
    hard = {name:source_sidecar(source,contract,cal,field) for name,field in
            (("true_address_nativeV","target"),("nonrequested_address_nativeV","sham"))}
    require(np.all(hard["true_address_nativeV"]!=hard["nonrequested_address_nativeV"]),
            "E377_calibration_oracle_sham_collision")
    patched = {name:hard_panel(old,base,model,wire,value,device) for name,value in hard.items()}
    answers = source_sidecar(source,contract,cal,"answer")
    answer_metrics = {name:binary_metrics(scores,answers) for name,scores in
                      {"baseline_stock":outputs[cal],**patched}.items()}
    runtime_phases["calibration_native_value_check"] = monotonic()-then
    require(pin==base.parameter_pin(model),"E377_original_checkpoint_changed")
    require(all(math.isfinite(v) and v>0 for v in runtime_phases.values()),"E377_development_clocks")
    return {"address_calibration":summary,"score_feature_collision":collision,
            "symbolic_source_oracle_exact":1.0,"answer_calibration":answer_metrics,
            "ancestor_parameters_raw_exact":True,"phase_wall_s":runtime_phases,
            "application_wall_s":monotonic()-start,"memory":old.peak(device),
            "final_wire_materialized":False,"old_ancestor_held_touched":False}


def calibration_gate(cells,roster):
    """Bind exact all-20 order before considering the preregistered finite canary."""
    require(len(cells)==len(roster)==20 and len(set(roster))==20,
            "E377_final_consideration_incomplete_20_cell_roster")
    for row,(seed,family) in zip(cells,roster,strict=True):
        require(row["seed"]==seed and row["family"]==family and row["status"]=="development_complete"
                and row["results"]["ancestor_parameters_raw_exact"] is True
                and row["results"]["final_wire_materialized"] is False
                and row["results"]["old_ancestor_held_touched"] is False
                and row["results"]["symbolic_source_oracle_exact"]==1.,
                "E377_calibration_gate_incomplete_cell_or_oracle")
        score = row["results"]["answer_calibration"]
        for name in ("true_address_nativeV","nonrequested_address_nativeV"):
            part=score[name]
            require(0<=part["strict_complete_16"]<=1 and part["rows"]==2304 and part["base_contexts"]==144,
                    "E377_calibration_answer_gate_shapes")
    fractions = tuple(np.array([r["results"]["answer_calibration"][key]["strict_complete_16"] for r in cells])
                      .reshape(5,4) for key in ("true_address_nativeV","nonrequested_address_nativeV"))
    truth,sham = (np.rint(x*144).astype(np.int64) for x in fractions)
    require(all(np.array_equal(a,b/144) for a,b in zip(fractions,(truth,sham),strict=True)),
            "E377_gate_requires_integer_complete_context_counts")
    gap=truth-sham
    seed_denominator=4*144
    total_denominator=20*144
    means_truth = truth.sum(axis=1)/seed_denominator
    means_gap = gap.sum(axis=1)/seed_denominator
    passing_seeds = (100*truth.sum(axis=1)>=90*seed_denominator)&(100*gap.sum(axis=1)>=70*seed_denominator)
    passed = bool(100*truth.sum()>=90*total_denominator and 100*gap.sum()>=70*total_denominator
                  and passing_seeds.sum()>=4)
    return {"all_20_cells_complete":True,"complete_nativeV_accuracy":float(truth.sum()/total_denominator),
            "complete_sham_accuracy":float(sham.sum()/total_denominator),
            "true_minus_sham":float(gap.sum()/total_denominator),"total_complete_context_trials":total_denominator,
            "passing_seed_count":int(passing_seeds.sum()),"complete_nativeV_per_seed":means_truth.tolist(),
            "true_minus_sham_per_seed":means_gap.tolist(),"native_value_calibration_gate_passed":passed,
            "final_materialization_authorized":False}
