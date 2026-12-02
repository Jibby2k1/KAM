"""Generated-only E376 contract test, including on-disk 50-cell validation."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import json
from math import fsum, sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import reduce_e376 as r


def dump(path, value):
    payload=(json.dumps(value,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n").encode("ascii")
    path.write_bytes(payload)
    return r.digest(payload)


def nmse_row(value, width):
    return {"mse":value,"rmse":sqrt(value),"nmse":value,
            "episodes":r.EPISODES,"labels":r.EPISODES*width}


def causal(value):
    windows={name:nmse_row(value,size) for name,size in r.WINDOWS.items()}
    return {"scores":{"adapted":windows,"own_prior_only":windows},
            "representation":{"teacher_representation_r2":.34,"teacher_coordinate_mean_square_error":[.1,.2,.3,.4],
                              "teacher_coordinate_normalized_error":[.2,.3,.4,.5],"zero_feature_reference_energy":1.,
                              "observations":r.WINDOW_ROWS*r.EPISODES}}


def probes(factors):
    geometry={"teacher_block_energy":.5,"learner_walsh_block_energy":.41,"matching_coordinate_frobenius":.44,
              "other_coordinate_frobenius":.01,"raw_singular_values":[.06,.07],
              "calibration_whitened_singular_values":[.1,.3]}
    surface={"r2_by_block":{"joint_affine":factors,"raw_identity":[.12,-.23]},"total_feature_energy":1.,
             "assessment_feature_norm_mean":.9,"assessment_feature_norm_std":.17,
             "by_teacher_factor":[dict(geometry,mask=mask) for mask in (3,12)]}
    fixed={"r2_by_block":{"joint_affine":[0.,0.]}}
    return {"surfaces":{"raw_4":surface,"normalized_4":surface,"raw_unmodulated_scalars":fixed,
                        "crossed_cue_features":fixed,"oracle_teacher_features":{
                            "joint_r2":{"raw_identity":1.},"r2_by_block":{"joint_affine":[1.,1.]}}}}


def generated_parents(home):
    den=[[1.+i/256,2.+i/256] for i in range(r.GROUPS)]
    base={"study":r.E340_STUDY,"lock_sha256":r.E340_LOCK,"stage_pin":r.E340_STAGE,"old_model_or_held_access":False}
    pins={str(s):{arch:r.digest(f"{s}/{arch}".encode()) for arch in r.ARCHES} for s in r.SEEDS}
    core={**base,"complete_fit_slots":30,"paired_init_weight_sha256":pins,
          "ordered_assessment_teacher_null_sha256":r.denominator_hash(den),
          "roles":{"fit":{s:{"episodes":r.UPDATES*12,"x_sha256":pin} for s,pin in r.FIT_TAPES.items()},
                   "causal_development":{"episodes":r.EPISODES,"x_sha256":r.CAUSAL_TAPE}}}
    prepared=home/"prepared.json"
    prep_pin=dump(prepared,core)
    parent={**base,"prepare_sha256":prep_pin,"native_source_or_earlier_model_read":False,
            "all_parent_held_roles_remain_closed":True,"all_30_matched_fit_terminals_authenticated":True,
            "all_fit_roles_completed_before_scored_data_opened":True,"assessment_pairing_group_count":r.GROUPS,
            "causal_episode_count":r.EPISODES,"bootstrap_draws":r.RESAMPLES,
            "terminal_safe_fit_sha256":{},"matched_fit_telemetry_aggregate":{}}
    for seed in r.SEEDS:
        for arch in r.ARCHES:
            common={str(age):{"new_checkpoint":{"tensor_sha256":pins[str(seed)][arch] if age==0 else
                   r.digest(f"prior/{seed}/{arch}/{age}".encode())},"causal_development":causal(.50)}
                   for age in r.AGES}
            for arm in (r.OLD_NATIVE,"balanced","reversed"):
                key=f"{seed}/{arch}/{arm}"
                parent["terminal_safe_fit_sha256"][key]=r.digest(key.encode())
                parent["matched_fit_telemetry_aggregate"][key]={"ages":common,"new_E337_affine_probe":probes([.22,.20])}
    parent_path=home/"parent.json"
    parent_pin=dump(parent_path,parent)
    canary=home/"physical-mock.json"
    canary_pin=dump(canary,{"study":r.E374_STUDY,"E360_stage_sha256":r.E374_E360_STAGE,"runtime":r.RUNTIME,
          "generated_only":True,"passes":True,"reported_cohort_is_independent_generated_no_parent_fit_opened":True,
          "source_commitments":{"current":{"episodes":240},"probe":{"episodes":144},"exact_input_episode_overlap":0},
          "by_architecture":{arch:{"passes":True,"common_edit_active_steps":5,"native_optimizer_state_exact_steps":8}
                             for arch in r.ARCHES},"peak":{"allocated_bytes":22,"reserved_bytes":44}})
    return (prepared,parent_path,canary), (core,parent), (prep_pin,parent_pin,canary_pin), den


def per_arm_outcome(architecture, arm):
    if architecture==r.ARCHES[0]:
        causal_map={r.NATIVE:.50,r.SCALE:.51,r.TANGENT:.512,r.RADIAL:.66,r.FULL:.667}
    else:
        causal_map={r.NATIVE:.50,r.SCALE:.51,r.TANGENT:.656,r.RADIAL:.514,r.FULL:.663}
    metrics={r.NATIVE:[.22,.20],r.SCALE:[.24,.30],r.TANGENT:[.42,.58],r.RADIAL:[.36,.31],r.FULL:[.12,.25]}
    return causal_map[arm],metrics[arm]


def make_panel(home, parents, pins, den):
    prep,parent=parents
    cells=home/"fit"
    cells.mkdir()
    for index,(seed,arch,arm) in enumerate(r.CELLS):
        folder=cells/f"cell-{index:02d}"
        folder.mkdir()
        value,factors=per_arm_outcome(arch,arm)
        score={"study":r.STUDY,"cell":index,"scores":[[w*(1-f) for w,f in zip(row,factors,strict=True)] for row in den],
               "null":den,"late":[value]*r.EPISODES}
        checksum=dump(folder/r.SCORE_NAME,score)
        prior=parent["matched_fit_telemetry_aggregate"][f"{seed}/{arch}/{r.OLD_NATIVE}"]
        prev=0
        total=Counter()
        ages={}
        for age in r.AGES:
            step=age-prev
            if age:
                engagement=({"engaged":step} if not (index==2 and age==1536) else {"inactive":step})
            else:
                engagement={}
            total.update(engagement)
            match=arm==r.NATIVE or age==0
            ages[str(age)]={
                "weight_tensor_sha256":prior["ages"][str(age)]["new_checkpoint"]["tensor_sha256"] if match else
                    r.digest(f"new/{index}/{age}".encode()),"causal_development":causal(value if age==1536 else .50),
                "update_clocks":{"wall_s":2.,"device_s":1.} if age else None,
                "causal_wall_s":.21,"causal_event_s":.12,"engagement":engagement}
            prev=age
        row={"study":r.STUDY,"status":"complete","protocol_sha256":r.PROTOCOL,
             "stage_manifest_sha256":r.E376_STAGE,"cell":index,"seed":seed,"architecture":arch,"arm":arm,
             "runtime":r.RUNTIME,"E374_generated_sha256":pins[2],"E340_development_sha256":pins[1],
             "E340_preparation_sha256":pins[0],"private_scores_sha256":checksum,
             "fit_tape_sha256":prep["roles"]["fit"][str(seed)]["x_sha256"],
             "causal_tape_sha256":prep["roles"]["causal_development"]["x_sha256"],
             "native_or_initial_match_ages":{str(age):True for age in (r.AGES if arm==r.NATIVE else (0,))},
             "cohort":ages,"probes":probes(factors),"updates":r.UPDATES,"parameters":r.PARAMETERS[arch],
             "engagement":dict(total),"average_selected_gradient":{"strength":.82,"shared_scale":.85,
                 "applied_to_stock_encoder_norm_ratio":1. if arm in (r.NATIVE,r.FULL) else 1.24,
                 "raw_tangent_norm":.6,"raw_radial_norm":.14},
             "probe_wall_s":.2,"probe_event_s":.13,"allocator":{"allocated_bytes":44,"reserved_bytes":88},
             "wall_s":20.,"prior_fitted_checkpoints_or_held_opened":False}
        dump(folder/r.TERM_NAME,row)
    return cells


def expect_fail(call, reason):
    try:
        call()
    except ValueError as exc:
        assert str(exc)==reason,(reason,str(exc))
        return
    raise AssertionError(f"Invalid generated case accepted: {reason}")


def invalid_cases(cells,prep,parent):
    use=lambda:r.validate_terminals(cells,prep,parent,r.E376_STAGE)
    missing=cells/"cell-49"
    tmp=cells.parent/"temp_saved"
    missing.rename(tmp)
    expect_fail(use,"E376_exact_50_cell_roster_required")
    tmp.rename(missing)
    target=missing/r.TERM_NAME
    initial=target.read_bytes()
    subject=json.loads(initial)
    score_paths=[]
    original=r.read_json
    def recording(path, **kwargs):
        if path.name==r.SCORE_NAME:
            score_paths.append(path)
        return original(path,**kwargs)
    for changes,reason in (
        ({"stage_manifest_sha256":"a"*64},"E376_terminal_scope_custody_or_roster_changed"),
        ({"causal_tape_sha256":"a"*64},"E376_terminal_scope_custody_or_roster_changed"),
        ({"fit_tape_sha256":"a"*64},"E376_terminal_scope_custody_or_roster_changed"),
        ({"engagement":{"engaged":r.UPDATES-1}},"E376_bad_trajectory_or_age_scan_count"),
        ({"engagement":{"inactive":r.UPDATES}},"E376_per_age_and_total_scan_counts_differ"),
        ({"updates":True},"E376_terminal_scope_custody_or_roster_changed"),
    ):
        dump(target,{**subject,**changes})
        with patch.object(r,"read_json",side_effect=recording):
            expect_fail(use,reason)
        assert not score_paths
    target.write_bytes(initial)
    scores=missing/r.SCORE_NAME
    score_init=scores.read_bytes()
    payload=json.loads(score_init)
    dump(scores,{**payload,"late":payload["late"][:-1]})
    expect_fail(lambda:r.private_scores(use(),prep),"input_sha256_changed")
    variants=(
        ({**payload,"late":payload["late"][:-1]},"E376_private_late_episode_scan_count_or_finiteness"),
        ({**payload,"late":[1.]*r.EPISODES},"E376_private_rows_do_not_reproduce_terminal_metrics"),
        ({**payload,"null":payload["null"][::-1]},"E376_group_order_or_teacher_energy_not_exact"),
        ({**payload,"cell":48},"E376_private_score_roster_changed"),
    )
    for changed,reason in variants:
        sig=dump(scores,changed)
        dump(target,{**subject,"private_scores_sha256":sig})
        expect_fail(lambda:r.private_scores(use(),prep),reason)
    target.write_bytes(initial)
    scores.write_bytes(score_init)
    return True


def shape_tapes(rows):
    return {(seed,arm):(rows[arm][i],)*r.EPISODES for i,seed in enumerate(r.SEEDS) for arm in r.ARMS}


def decision_fixtures():
    repeated=lambda x:[x]*len(r.SEEDS)
    baseline={r.NATIVE:repeated(.5),r.SCALE:repeated(.50),r.TANGENT:repeated(.50)}
    # Each radial context clears in four seeds, but the common intersection is three.
    numbers={**baseline,r.RADIAL:[.7,.7,.7,.7,.45],r.FULL:[.7,.7,.7,.45,.7]}
    outcomes=r.episode_reduce(shape_tapes(numbers),37)
    signs=r.architecture_decisions(outcomes,True)
    rad=signs["components"]["radial"]
    assert signs["complete_decrease_reproduction"] and rad["same_positive_seed_count"]==3
    assert all(rad["paired_component_additions_clear_magnitude_and_95_interval"].values())
    assert not rad["explains_registered_training_harm"]
    joint={**baseline,r.TANGENT:repeated(.64),r.RADIAL:repeated(.66),r.FULL:repeated(.80)}
    effects=r.episode_reduce(shape_tapes(joint),37)
    actual=r.architecture_decisions(effects,True)
    assert actual["supports_joint_component_harm"] and all(not item["explains_registered_training_harm"]
                                                            for item in actual["components"].values())
    assert not r.architecture_decisions(effects,False)["supports_joint_component_harm"]
    assert not r.equiv({"fixed_seed_paired_interval_90":[-.05,.03]})
    assert not r.equiv({"fixed_seed_paired_interval_90":[-.03,.05]})
    assert r.equiv({"fixed_seed_paired_interval_90":[-.049,.049]})
    assert not r.strong({"mean":.099999,"fixed_seed_paired_interval_95":[.07,.12],"positive_seeds":list(r.SEEDS)})
    assert not r.strong({"mean":.10,"fixed_seed_paired_interval_95":[0.,.12],"positive_seeds":list(r.SEEDS)})
    assert r.strong({"mean":.10,"fixed_seed_paired_interval_95":[.001,.12],"positive_seeds":list(r.SEEDS)})
    # Paired rare episode can remove the positive lower bound despite a practical mean.
    rows=shape_tapes(joint)
    for seed in r.SEEDS:
        rows[seed,r.FULL]=(.5,)*(r.EPISODES-1)+(.5+r.EPISODES*.12,)
    rare=r.episode_reduce(rows,257)[r.RESPONSE]
    assert rare["mean"]>.10 and rare["fixed_seed_paired_interval_95"][0]==0
    assert not r.strong(rare)
    # Weakest factor must follow changing sample group, and is not fixed at the first factor.
    den=((1.,1.),)*r.GROUPS
    errors={(s,a):((0.,.1),)*96+((1.2,0.),)*96 for s in r.SEEDS for a in r.ARMS}
    weakest=r.probe_reduce(errors,den,53)
    a,b=(weakest[k][r.NATIVE]["mean"] for k in ("first_factor_r2","weakest_factor_r2"))
    assert a==b==.4
    assert abs(r.score_pair(errors[r.SEEDS[0],r.NATIVE],(192.,192.),((0,192),))[1]-.9)<1e-14
    independently_reproduced_weak=[]
    g=Random(r.GROUP_BOOTSTRAP)
    for _ in range(53):
        draw=[g.randrange(192) for _ in range(192)]
        scores=[1-fsum(errors[r.SEEDS[0],r.NATIVE][i][j] for i in draw)/192 for j in (0,1)]
        independently_reproduced_weak.append(min(scores))
    lo,hi=weakest["weakest_factor_r2"][r.NATIVE]["fixed_seed_paired_interval_95"]
    assert abs(lo-r.percentile(independently_reproduced_weak,.025))<=1e-14
    assert abs(hi-r.percentile(independently_reproduced_weak,.975))<=1e-14
    independently_reproduced_rare=[]
    g=Random(r.EPISODE_BOOTSTRAP)
    for _ in range(257):
        picks=[g.randrange(384) for _ in range(384)]
        independently_reproduced_rare.append(.12*picks.count(383))
    assert abs(rare["fixed_seed_paired_interval_95"][1]-r.percentile(independently_reproduced_rare,.975))<=1e-14
    return True


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        paths,values,pins,den=generated_parents(root)
        with patch.multiple(r,E340_PREPARED=pins[0],E340_DEVELOPMENT=pins[1],E374_CANARY=pins[2],
                            NULL_TAPE=r.denominator_hash(den)):
            prep,parent=r.frozen_inputs(*paths)
            cells=make_panel(root,values,pins,den)
            checked=r.validate_terminals(cells,prep,parent,r.E376_STAGE)
            scores,denominator=r.private_scores(checked,prep)
            summary=r.scope_summaries(checked,scores,denominator)
            actual=[summary[a]["decisions"] for a in r.ARCHES]
            assert all(v["complete_decrease_reproduction"] and v["each_edited_trajectory_engaged_at_least_20pct"]
                       for v in actual)
            assert actual[0]["components"]["radial"]["explains_registered_training_harm"]
            assert not actual[0]["components"]["tangent"]["explains_registered_training_harm"]
            assert actual[1]["components"]["tangent"]["explains_registered_training_harm"]
            assert not actual[1]["components"]["radial"]["explains_registered_training_harm"]
            assert summary[r.ARCHES[0]]["activity"]["minimum_tail_active_fraction_descriptive"]==0
            assert summary[r.ARCHES[0]]["activity"]["minimum_whole_active_fraction"]==.5
            assert summary[r.ARCHES[1]]["activity"]["minimum_whole_active_fraction"]==1.
            assert invalid_cases(cells,prep,parent)
    assert decision_fixtures()
    assert args.output.parent.is_dir()
    with args.output.open("xb") as file:
        value={"study":r.STUDY,"protocol_sha256":r.PROTOCOL,"fit_stage_sha256":r.E376_STAGE,
               "generated_only_no_actual_fit_score_or_source_reads":True,"synthetic_matched_cells_scanned":50,
               "synthetic_ordered_episodes_per_cell":384,"synthetic_paired_probe_groups_per_cell":192,
               "full_registered_bootstrap_draws_in_both_architectures":r.RESAMPLES,
               "independent_resampled_episode_and_switching_weakest_factor_replay":True,
               "all_receipt_checks_precede_any_private_score_opening":True,
               "all_generated_pass_near_boundary_joint_and_same_seed_failures_verified":True,
               "invalid_stage_source_counts_hash_roster_and_score_reconstruction_rejected":True,
               "tail_engagement_kept_descriptive":True,"role_scope_unchanged":True}
        file.write((json.dumps(value,sort_keys=True,indent=2)+"\n").encode("ascii"))
    print("E376 generated 50-cell reducer, custody and independent decision checks pass.")


if __name__=="__main__":
    main()
