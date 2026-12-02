"""Independent generated CPU exactness, intervention witnesses, and reducer tests."""
from argparse import ArgumentParser
from copy import deepcopy
from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import intervention_e364 as op
import metrics_e364 as m
import run_e364 as runner
import source_e364 as src


def exact_generated_witnesses():
    q = Fraction
    vec = lambda *x: tuple(q(y) for y in x)
    add = lambda a,b: tuple(x+y for x,y in zip(a,b,strict=True))
    sub = lambda a,b: tuple(x-y for x,y in zip(a,b,strict=True))
    dot = lambda a,b: sum(x*y for x,y in zip(a,b,strict=True))
    d0,d1 = vec(-1,0),vec(1,0)
    decode = vec(1,0)
    rescue = dot(d0,decode)<0<dot(d1,decode)
    invariant_content = dot(sub(d0,d0),decode)==0
    encoded = sub(vec(0,1),vec(0,-1))
    representation_not_use = dot(encoded,vec(0,1))==2 and dot(encoded,decode)==0
    suppress = lambda r: (-r[0],q(0))
    zero = vec(0,0)
    terminal = lambda r: add(r,suppress(r))
    earlier = tuple(dot(terminal(add(zero,d)),decode) for d in (d0,d1))
    later = tuple(dot(add(terminal(zero),d),decode) for d in (d0,d1))
    bypass = earlier==(0,0) and later==(-1,1)
    verified = 0
    branch = lambda r: (r[0]*r[1]/3,r[0]/4-r[1]**2)
    u = lambda r: add(r,branch(r))
    for z,a,b in product((vec(0,0),vec(1,2),vec(-4,3),vec(2,-3)),repeat=3):
        earlier = sub(u(add(z,a)),u(add(z,b)))
        later = sub(add(u(z),a),add(u(z),b))
        assert sub(earlier,later)==sub(branch(add(z,a)),branch(add(z,b)))
        verified += 1
    assert verified==64
    return {"address_supplied_with_bit_correct_use":rescue,
            "invariant_value_has_zero_content_transport":invariant_content,
            "perfect_value_separation_head_orthogonal":representation_not_use,
            "late_bypass_succeeds_under_early_suppression":bypass,
            "rational_mediator_identity_64":True}


def expect_fail(operation, clue):
    try:
        operation()
    except ValueError as problem:
        assert clue in str(problem), str(problem)
    else:
        raise AssertionError(f"bad fixture accepted at {clue}")


def generated_geometry(env):
    import source_e301 as grammar
    with patch.object(grammar,"panel", wraps=grammar.panel) as ancestor_e301_panel:
        with patch.object(env.source,"_panel", wraps=env.source._panel) as ancestor_e322_panel:
            panels, seal = runner.source_check(env)
        assert all(call.args[1]=="dev" for call in ancestor_e322_panel.call_args_list)
    assert all(call.args[1]=="dev" for call in ancestor_e301_panel.call_args_list)
    assert sorted(seal["roles"])==["assessment","calibration"]
    assert seal["roles"]["assessment"]["earlier_sham_rows"] == 2464
    assert seal["roles"]["assessment"]["later_sham_rows"] == 608
    assert seal["roles"]["calibration"]["carrier_rows"]==768
    panel, scorer = panels["assessment"]
    expect_fail(lambda: src.literal(tuple([1] * src.WIDTH)), "literal_first_alias_suffix")
    malformed = deepcopy(panel)
    malformed.partner[0,0,0] = 1
    expect_fail(lambda:src.independent_audit(malformed,scorer),"partner_not_quartet_involution")
    malformed = deepcopy(panel)
    malformed.quiet_wires[0,0,0] = malformed.wires[0,0,0]
    expect_fail(lambda:src.independent_audit(malformed,scorer),"typed_donor_or_header_algebra_invalid")
    malformed = deepcopy(panel)
    malformed.target[0,0,0] = src.BIT_POSITIONS[0] + 1
    expect_fail(lambda:src.independent_audit(malformed,scorer),"typed_donor_or_header_algebra_invalid")
    batch = panel.batch(0, 0)
    tensor = torch.arange(src.BATCH * op.HEADS * src.WIDTH * op.DIM,dtype=torch.float32).reshape(
            src.BATCH, op.HEADS, src.WIDTH, op.DIM).transpose(1,2).contiguous().transpose(1,2)
    new = -torch.ones((src.BATCH, op.DIM))
    after = op.replace_last_active(tensor,new)
    differences = (after!=tensor).nonzero()
    assert differences.shape==(src.BATCH*op.DIM,4) and (differences[:,1]==0).all()
    assert (differences[:,2]==src.WIDTH-1).all() and tensor.stride()==after.stride()
    expect_fail(lambda:op.select(tensor,torch.full((src.BATCH,),48,dtype=torch.long)),
                "selection_geometry")
    expect_fail(lambda:op.replace_last_active(tensor,new.double()),"edit_shape_or_dtype")
    model_delta = torch.zeros((src.BATCH,op.MODEL_DIM), dtype=torch.float64)
    terminal = torch.zeros_like(model_delta,dtype=torch.float32)
    terminal[0,0] = -0.
    assert op.exact(op.replay_delta(terminal,model_delta), terminal)
    expect_fail(lambda:op.replay_delta(terminal,model_delta+float("nan")),"late_delta_geometry")
    return panels,seal


def synthetic_views(panel, scorer, offsets):
    one = lambda n: np.ones((n,),dtype=np.float64)
    canonical_label = scorer.answer
    observations = [[],[]]
    for i in (0,1):
        labels = canonical_label[i].reshape(-1)
        for j in offsets:
            label = labels[j:j+src.BATCH]
            sigma = 2*label.astype(np.float64)-1
            # Stock ties. Supplied correct content yields truthful logits. Wrong
            # content yields a counterfactual. Late / truth is intentionally unchanged.
            logits = {}
            for arm in op.MODES:
                z = np.zeros_like(sigma)
                if arm in ("early_target","late_target","quiet_nonrequested_bit"):
                    z = sigma
                elif arm=="opposite_target_bit":
                    z = -2*sigma
                logits[arm] = np.column_stack((np.zeros_like(z),z))
            rank = {k:one(src.BATCH) for k in m.RANK_FIELDS}
            rank["target_probability_all_48"] *= 0.24
            delta = np.zeros((src.BATCH,op.DIM))
            delta[:,0] = 2*sigma
            geometry = {k:one(src.BATCH) for k in op.GEOMETRY_FIELDS}
            observations[i].append({"logits":logits,"rank":rank,"geometry":geometry,
                                     "paired_v_displacement":delta,"v_norm":one(src.BATCH)})
    return observations


def check_reducer(panels,env):
    panel, scorer = panels["assessment"]
    core = m.row_readout(synthetic_views(panel,scorer,range(0,panel.nrows,src.BATCH)), panel,scorer,
                         np.asarray([2.,0.,0.,0.,0.,0.,0.,0.]))
    earlier = runner.component_earlier_counts(panel)
    m.audit_cell(core,earlier)
    assert sum(earlier)==2464
    result = m.reduce({key:core for key in m.ROSTER},earlier)
    assert result["decisions"]=={
        "early_oracle_address_rescue":True,"equal_bit_noninferiority_vs_stock":True,
        "directional_target_content_specificity_earlier_sham":True,"practical_late_residual_bypass":False}
    means = result["absolute_metrics"]
    assert means["stock/strict_row"]["point"]==0 and means["stock/canonical_row"]["point"]==.5
    assert means["stock/tied_row"]["point"]==1
    assert abs(means["stock/NLL"]["point"]-np.log(2))<=5e-15
    assert means["early_target/strict_all"]["point"]==1
    assert means["content/strict_honest_and_counterfactual_all"]["point"]==1
    assert means["content/directional_specificity_earlier_minus_abs_sham"]["point"]==3
    assert means["probe/paired_calibrated_strict"]["point"]==1
    assert means["probe/paired_balanced_permutation_strict"]["point"]==.5
    assert result["paired_contrasts"]["late_minus_early_strict_difference_in_differences"]["point"]==0
    assert result["paired_contrasts"]["causal_target_bit_specificity_over_earlier_sham_magnitude"][
        "eligible_count_per_checkpoint"]==2464
    bad = deepcopy(core)
    bad["content/abs_sham_response"]["count"][0] -= 1
    expect_fail(lambda:m.audit_cell(bad,earlier),"invalid_component_effective_denominator")
    expect_fail(lambda:m.reduce({key:core for key in m.ROSTER[:-1]},earlier), "missing_or_duplicate_matched_cell")
    # Unequal component sizes verify ratio of sums, with a distinct scope from equal component mean.
    counts = np.arange(1,13,dtype=np.float64)
    n = np.broadcast_to(np.array([1]+[0]*11),(5,4,12))
    groups, seeds = m.loop_indices()
    s = m.stats(n,counts,groups,seeds)
    q = np.quantile((groups==0).sum(axis=1)/counts[groups].sum(axis=1),(.025,.975)).tolist()
    assert abs(s["point"]-1/78)<=2e-17
    assert all(abs(a-b)<=5e-17 for a,b in zip(s["fixed_seed_paired_component_interval_95"],q,strict=True))
    with TemporaryDirectory(dir=runner.HERE) as directory:
        cells = Path(directory)
        args = SimpleNamespace(cells=cells,stage_pin="a"*64,canary_pin="b"*64)
        canary = {"projected_full_cell_seconds":100.}
        runtime = {"device":"synthetic"}
        roster = tuple({"seed":seed,"family":family,"slot":i}
                       for i,(seed,family) in enumerate(m.ROSTER))
        rows = []
        for i,record in enumerate(roster):
            receipt = {**runner.metadata(args.stage_pin,runner.PARENT_E357_RESULT),
                "status":"complete","canary_sha256":args.canary_pin,"cell":i,"exact_parent_fit":record,
                "complete_grid_and_stock_locality_pass":True,"parent_held_touched":False,
                "parent_E332_authorization_sha256":env.prev.PARENT_E332_AUTHORIZATION,
                "assessment_batches":48,"calibration_batches":12,"assessment_contexts":384,
                "allocated_runtime":runtime,"earlier_component_counts":earlier,
                "local_calibration_probe":{"axis_norm":1.,"axis_sha256":"c"*64,"calibration_prediction_conditioned":False,
                                           "fit_rows":768,"nonzero":True},
                "max_observed_accounting_errors":{"mediator_max_rel_error":0.,"late_delta_max_rel_error":0.,
                    "early_normalized_head_margin_error_max_abs":0.,"late_normalized_head_margin_error_max_abs":0.},
                "hardware":{"allocator_peaks":{"allocated_bytes":12,"reserved_bytes":24},"wall_s":90.,
                            "admission_projected_seconds":100.},
                "component_sums_counts":core}
            name = cells/f"cell-{i:02d}.json"
            env.prev.write(name,receipt)
            rows.append((name,receipt))
        safe = runner.safe_reduce(args,env,canary,runtime,None,roster)
        assert safe["exact_completed_cells"]==20 and safe["decisions"]==result["decisions"]
        assert "component_sums_counts" not in safe and len(set(safe["terminal_receipt_sha256"]))==20
        file,receipt = rows[19]
        file.unlink()
        expect_fail(lambda:runner.safe_reduce(args,env,canary,runtime,None,roster), "terminal_full_array_required")
        env.prev.write(file,{**receipt,"status":"partial"})
        expect_fail(lambda:runner.safe_reduce(args,env,canary,runtime,None,roster), "terminal_model_or_custody_pin_failed")
    return True


def canary_schema(env):
    conf = env.p["runtime"]
    runtime = {"device":"cuda","gpu":conf["gpu"],"torch":conf["torch"],"cuda":conf["cuda"],
               "precision":conf["cuda_precision"],"tf32":False}
    err = {"late_delta_max_rel_error":1e-8,"mediator_max_rel_error":1e-7,
           "early_normalized_head_margin_error_max_abs":.008,"late_normalized_head_margin_error_max_abs":.009}
    assessment = [{"wall_seconds":.25,"cuda_event_seconds":.1},{"wall_seconds":.3,"cuda_event_seconds":.11}]
    calibration = [{"wall_seconds":.04,"cuda_event_seconds":.009}]*2
    panels = {arm:{str(i):{"assessment":assessment,"calibration":calibration,"full_repeated_bits_exact":True,
                          "max_accounting_errors":err} for i in (0,1)} for arm in m.FAMILIES}
    stage = "a"*64
    sample = {**runner.metadata(stage,runner.PARENT_E357_RESULT),"runtime":runtime,
              "generated_only_no_parent_checkpoint_or_old_held":True,"passes":True,
              "assessment_batches":48,"calibration_batches":12,"forward_calls_per_cell":588,
              "exact_rational_witnesses":exact_generated_witnesses(),
              "physical_allocator_peaks":{"allocated_bytes":23,"reserved_bytes":55},
              "same_shape_full_grid":panels,"measured_canary_setup_and_elapsed_s":5.,
              "worst_warmed_B64_assessment_s":.3,"worst_warmed_B64_calibration_s":.04,
              "projected_full_cell_seconds":5.+48*.3+12*.04+40}
    assert runner.check_canary(sample,stage,env.p)==runtime
    # Legit numeric stop, forged timing report, bool as GPU resource, and dtype mismatch.
    for key,val,expected in (
        ("passes",False,"canary_not_qualified"),
        ("projected_full_cell_seconds",7.,"projection_gate_failed"),
        ("physical_allocator_peaks",{"allocated_bytes":True,"reserved_bytes":55},"canary_not_qualified"),
        ("runtime",dict(runtime,torch="different"),"canary_not_qualified"),
    ):
        bad = dict(sample, **{key:val})
        expect_fail(lambda:runner.check_canary(bad,stage,env.p),expected)
    return True


def main():
    p = ArgumentParser()
    for key in ("--e357-stage","--e332-stage","--e357-result"):
        p.add_argument(key,type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    env = runner.import_ancestors(args,checked_stage=False)
    old = env.cfg.old
    runtime = old.runtime(env.p,"cpu")
    exact_controls = exact_generated_witnesses()
    assert all(exact_controls.values())
    panels,source_seal = generated_geometry(env)
    checked = []
    errors = {}
    for family in m.FAMILIES:
        model = old.make(env.p,m.SEEDS[0],family,"cpu").eval().requires_grad_(False)
        before = env.base.parameter_pin(model)
        panel = panels["assessment"][0]
        for d in (0,1):
            for i in (0,panel.nrows-src.BATCH):
                read = op.assessment_batch(panel.batch(d,i),old,env.base,model,"cpu")
                exact = op.assessment_batch(panel.batch(d,i),old,env.base,model,"cpu")
                assert runner.all_bits_equal(read,exact)
                checked.append((family,d,i))
                for k,v in read["accounting"].items():
                    errors[k] = max(errors.get(k,0.),v)
        cal, cs = panels["calibration"]
        d0 = op.calibration_batch(cal.batch(0,0),old,env.base,model,"cpu")
        d1 = op.calibration_batch(cal.batch(0,0),old,env.base,model,"cpu")
        assert runner.all_bits_equal(d0,d1) and env.base.parameter_pin(model)==before
    require_reducer = check_reducer(panels,env)
    assert canary_schema(env) and require_reducer
    receipt = {"study":runner.STUDY,"protocol_sha256":runner.PROTOCOL,"source_sha256":runner.SOURCE,
               "runtime":runtime,"no_pretrained_checkpoint_or_HPG_or_old_held":True,
               "all_four_family_directions_first_last_B64_trials":len(checked),
               "all_repeat_numeric_bits_and_identity_locality_exact":True,"exact_arithmetic_witnesses":exact_controls,
               "source_counts":{name:source_seal["roles"][name]["carrier_rows"] for name in panels},
               "exact_source_exclusions_reconstructed":True,"malformed_geometry_and_dtype_rejected":True,
               "independent_reducer_and_guard_fixture":True,"terminal_reducer_complete_synthetic_array_and_rejects_partial":True,
               "numeric_accounting_max_observed":errors,
               "metric_columns":len(m.METRICS)}
    env.prev.write(args.output,receipt)
    print(f"Verified {len(checked)} real-decoder generated B64 grids, exact source custody, and distinct causal witnesses.")


if __name__=="__main__":
    main()
