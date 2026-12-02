"""E376 generated-development authentication, paired analysis and aggregate release."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from math import fsum, isfinite
import os
from pathlib import Path
from random import Random
import re
from struct import pack


STUDY = "kam-e376-shared-dose-radial-tangent-fit-v1"
PROTOCOL = "1a6d5d473a20018f2a25570c1d0c68349a154e8105d2652ed9e9544a2575ce3b"
E340_STUDY = "kam-e340-factor-gradient-redistribution-v1"
E340_STAGE = "042f12d1ddd12b877acdf62ca8840d3852868eb52871767ed83b1a3300832e35"
E340_LOCK = "eef45eba3bbff60d758928b7a5d4a9bd514289d5f1b965955fe63fb98b5ee911"
E340_PREPARED = "9413bd0ed46ccdcbb7fd260f8879e4f05155a7262c043b9a45330b8a87506be8"
E340_DEVELOPMENT = "cd62eff5032258f22f7f11254e3e640fa56ddcfe2d2ee5d8c5a25b231f05e44e"
E374_STUDY = "kam-e374-cloned-step-normalization-radial-v1"
E374_E360_STAGE = "57d651529f03fca48a11b70ed8bbfff0ceeb12fc9a1b1ed08a8c36ecc8dbc7b5"
E374_CANARY = "090dcc3652198f116b293d98ce5e1d6ba9248db9a7215d1273a20fd5ba4eaa77"
E376_STAGE = "f5e630489f8c62e9f5bb1e33ae0d1d29f9dd29260c9f1a9cfb01888d7cf47b6c"
FIT_TAPES = {
    "340031":"3f2fff29891dcedb9811717687266e4134ccdda301630e407a6c413a08f07214",
    "340047":"ea70782bdca60eee54ab64e971b20107dd02a711494194de4ca4f2fdfc9b36d5",
    "340059":"eb352e353e204d68af7d9340851486c78cc036234fa9a6a748ed4f73f6cd0011",
    "340063":"f2274a276dc5dc07994fb1a457b3de6e00117674411131eba19da40d8d1de5a3",
    "340087":"81c11ae910e9577ef56e4af3b344ebed456a2d093e919f0f4e3cae03b07f8556",
}
CAUSAL_TAPE = "51bc8b6de553ac5de7b9a0ab36c8fede6875d36b5e9c1ae6de39874fdf4987dc"
NULL_TAPE = "ae8ca5f26556b37bdfd440f7f1657be0d5b91ac1cc782cabcdcabd16fe28eba4"
NATIVE, FULL, TANGENT, RADIAL, SCALE = ARMS = (
    "native", "full_decrease", "tangent_decrease", "radial_decrease", "scale_only"
)
OLD_NATIVE = "native_teacher"
ARCHES = ("K4-adaptive", "T1-adaptive")
SEEDS = (340031, 340047, 340059, 340063, 340087)
CELLS = tuple((seed, arch, arm) for seed in SEEDS for arch in ARCHES for arm in ARMS)
PARAMETERS = {"K4-adaptive": 12485, "T1-adaptive": 12506}
AGES, UPDATES, TAIL = (0, 256, 768, 1536), 1536, "1536"
GROUPS, CALIBRATION, EPISODES, WINDOW_ROWS = 192, 96, 384, 24
WINDOWS = {"first":1,"early":12,"late":12,"full":24}
RESAMPLES, GROUP_BOOTSTRAP, EPISODE_BOOTSTRAP = 4096, 376103, 376107
HARM, EQUIV, FAVORABLE, ENGAGEMENT = .10, .05, 4, .20
RUNTIME = {"cuda": "12.8", "device": "cuda", "gpu": "NVIDIA L4", "optimizer_graph_captured": False,
           "precision": "deterministic FP32 TF32 off", "sdpa_flash_enabled": True, "torch": "2.8.0+cu128"}
HEX = re.compile(r"[0-9a-f]{64}\Z")
TERM_NAME = "terminal.safe.json"
SCORE_NAME = "development.private.json"
TERM_FIELDS = {
    "study", "status", "protocol_sha256", "stage_manifest_sha256", "cell", "seed", "architecture", "arm", "runtime",
    "E374_generated_sha256", "E340_development_sha256", "E340_preparation_sha256", "private_scores_sha256",
    "fit_tape_sha256", "causal_tape_sha256", "native_or_initial_match_ages", "cohort", "probes", "updates",
    "parameters", "engagement", "average_selected_gradient", "probe_wall_s", "probe_event_s",
    "allocator", "wall_s", "prior_fitted_checkpoints_or_held_opened",
}
AGE_FIELDS = {"weight_tensor_sha256","causal_development","update_clocks","causal_wall_s","causal_event_s","engagement"}
GRAD_FIELDS = {"strength","shared_scale","applied_to_stock_encoder_norm_ratio","raw_tangent_norm","raw_radial_norm"}

RESPONSE = "full_decrease_minus_native"
RADIAL_ALONE, RADIAL_WITH = "radial_decrease_minus_scale_only", "full_decrease_minus_tangent_decrease"
TANGENT_ALONE, TANGENT_WITH = "tangent_decrease_minus_scale_only", "full_decrease_minus_radial_decrease"
CONTRASTS = {
    RESPONSE: ((FULL,1),(NATIVE,-1)),
    RADIAL_ALONE: ((RADIAL,1),(SCALE,-1)),
    RADIAL_WITH: ((FULL,1),(TANGENT,-1)),
    TANGENT_ALONE: ((TANGENT,1),(SCALE,-1)),
    TANGENT_WITH: ((FULL,1),(RADIAL,-1)),
    "factorial_interaction": ((FULL,1),(TANGENT,-1),(RADIAL,-1),(SCALE,1)),
    "scale_only_minus_native": ((SCALE,1),(NATIVE,-1)),
}
def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def exact_fields(value, required, reason):
    need(type(value) is dict and set(value) == set(required), reason)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def pin(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def number(value):
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def nonnegative(value):
    return number(value) and value >= 0


def positive(value):
    return number(value) and value > 0


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "duplicate_json_object_field")
        result[key] = value
    return result


def finite_tree(value):
    if type(value) is dict:
        return all(finite_tree(item) for item in value.values())
    if type(value) in (list, tuple):
        return all(finite_tree(item) for item in value)
    return value is None or type(value) in (str, bool) or number(value)


def read_json(path, *, expected=None, max_bytes=2_500_000):
    need(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= max_bytes,
         "unavailable_or_overbound_input")
    payload = path.read_bytes()
    need(0 < len(payload) <= max_bytes, "input_size_changed_during_read")
    sha = digest(payload)
    need(expected is None or (pin(expected) and expected == sha), "input_sha256_changed")
    parsed = json.loads(payload, object_pairs_hook=unique_object)
    need(type(parsed) is dict and finite_tree(parsed), "invalid_or_nonfinite_input_json")
    return parsed, sha


def proof_scope(probes):
    surfaces = probes["surfaces"]
    oracle = surfaces["oracle_teacher_features"]
    need(oracle["joint_r2"]["raw_identity"] == 1 and
         all(value >= .999 for value in pair(oracle["r2_by_block"]["joint_affine"], number)) and
         all(abs(value) <= 5e-8 for name in ("raw_unmodulated_scalars", "crossed_cue_features")
             for value in pair(surfaces[name]["r2_by_block"]["joint_affine"], number)),
         "affine_probe_registered_controls_failed")
    output = {}
    for name in ("raw_4", "normalized_4"):
        surface = surfaces[name]
        factors = surface["by_teacher_factor"]
        need(type(factors) is list and len(factors) == 2 and [f["mask"] for f in factors] == [3, 12],
             "probe_factor_order_changed")
        features = tuple(surface[key] for key in ("total_feature_energy", "assessment_feature_norm_mean",
                                                  "assessment_feature_norm_std"))
        need(all(nonnegative(item) for item in features), "invalid_feature_energy_or_norm")
        output[name] = {
            "total_feature_energy": features[0], "feature_norm_mean": features[1], "feature_norm_std": features[2],
            "raw_r2_by_factor": pair(surface["r2_by_block"]["raw_identity"], number),
            "joint_affine_r2_by_factor": pair(surface["r2_by_block"]["joint_affine"], number),
            "factor_geometry": [factor_geometry(f) for f in factors],
        }
    return output


def pair(items, validator):
    need(type(items) in (tuple, list) and len(items) == 2 and all(validator(item) for item in items),
         "invalid_two_factor_telemetry")
    return tuple(items)


def factor_geometry(factor):
    scalar = ("mask", "teacher_block_energy", "learner_walsh_block_energy",
              "matching_coordinate_frobenius", "other_coordinate_frobenius")
    need(all(nonnegative(factor[key]) for key in scalar), "invalid_factor_geometry")
    return {**{key: factor[key] for key in scalar},
            "raw_singular_values": pair(factor["raw_singular_values"], nonnegative),
            "calibration_whitened_singular_values": pair(factor["calibration_whitened_singular_values"], nonnegative)}


def matrix(items, length):
    need(type(items) is list and len(items) == length, "wrong_ordered_matrix_length")
    return tuple(pair(row, nonnegative) for row in items)


def denominator_hash(denoms):
    return digest(b"".join(pack("<2d", *row) for row in denoms))


def percentile(values, fraction, *, sorted_input=False):
    ordered = values if sorted_input else sorted(values)
    location = (len(ordered) - 1) * fraction
    left = int(location)
    right = min(left + 1, len(ordered) - 1)
    remainder = location - left
    return (1 - remainder) * ordered[left] + remainder * ordered[right]


def weights(size, draws, seed):
    rng = Random(seed)
    for _ in range(draws):
        yield tuple(sorted(Counter(rng.randrange(size) for _ in range(size)).items()))


def memory(peak):
    exact_fields(peak, {"allocated_bytes","reserved_bytes"}, "wrong_allocator_telemetry")
    a,r = (peak[k] for k in ("allocated_bytes","reserved_bytes"))
    need(type(a) is type(r) is int and 0 < a <= r <= 4*1024**3,"owner_allocator_limit")


def frozen_inputs(prepared_path, parent_path, canary_path):
    prepared,_ = read_json(prepared_path,expected=E340_PREPARED)
    parent,_ = read_json(parent_path,expected=E340_DEVELOPMENT)
    canary,_ = read_json(canary_path,expected=E374_CANARY)
    need(prepared["study"] == parent["study"] == E340_STUDY and
         prepared["stage_pin"] == parent["stage_pin"] == E340_STAGE and
         prepared["lock_sha256"] == parent["lock_sha256"] == E340_LOCK and
         parent["prepare_sha256"] == E340_PREPARED and prepared["complete_fit_slots"] == 30 and
         prepared["old_model_or_held_access"] is parent["old_model_or_held_access"] is False and
         parent["native_source_or_earlier_model_read"] is False and
         parent["all_parent_held_roles_remain_closed"] is True and
         parent["all_30_matched_fit_terminals_authenticated"] is True and
         parent["all_fit_roles_completed_before_scored_data_opened"] is True and
         (parent["assessment_pairing_group_count"], parent["causal_episode_count"], parent["bootstrap_draws"]) ==
         (GROUPS, EPISODES, RESAMPLES), "E340_generated_custody_or_roster_changed")
    old_cells = {f"{seed}/{arch}/{arm}" for seed in SEEDS for arch in ARCHES
                 for arm in (OLD_NATIVE, "balanced", "reversed")}
    need(set(parent["matched_fit_telemetry_aggregate"]) == set(parent["terminal_safe_fit_sha256"]) == old_cells and
         all(pin(x) for x in parent["terminal_safe_fit_sha256"].values()), "E340_incomplete_parent_fit_controls")
    roles=prepared["roles"]
    causal=roles["causal_development"]
    need(set(prepared["paired_init_weight_sha256"])==set(map(str,SEEDS))==set(roles["fit"])
         and prepared["ordered_assessment_teacher_null_sha256"]==NULL_TAPE
         and causal["episodes"]==EPISODES and causal["x_sha256"]==CAUSAL_TAPE, "E340_source_roles_or_pairing_changed")
    for seed in SEEDS:
        frozen=roles["fit"][str(seed)]
        initial=prepared["paired_init_weight_sha256"][str(seed)]
        need(frozen["episodes"]==UPDATES*12 and frozen["x_sha256"]==FIT_TAPES[str(seed)] and
             set(initial)==set(ARCHES) and all(pin(x) for x in initial.values()), "E340_fit_or_initialization_pin_changed")
    validate_canary(canary)
    return prepared,parent


def validate_canary(canary):
    need(canary["study"]==E374_STUDY and canary["E360_stage_sha256"]==E374_E360_STAGE
         and canary["runtime"]==RUNTIME and canary["generated_only"] is True and canary["passes"] is True
         and canary["reported_cohort_is_independent_generated_no_parent_fit_opened"] is True
         and canary["source_commitments"]["exact_input_episode_overlap"]==0
         and canary["source_commitments"]["current"]["episodes"]==240
         and canary["source_commitments"]["probe"]["episodes"]==144
         and set(canary["by_architecture"])==set(ARCHES), "E374_physical_generated_admission_failed")
    memory(canary["peak"])
    for row in canary["by_architecture"].values():
        need(type(row["common_edit_active_steps"]) is int and 2<=row["common_edit_active_steps"]<=8
             and type(row["native_optimizer_state_exact_steps"]) is int
             and row["native_optimizer_state_exact_steps"]==8 and row["passes"] is True,
             "E374_exact_paired_adamw_control_not_admitted")


def counters(value, expected):
    need(type(value) is dict and set(value)<={"engaged","inactive"}
         and all(type(x) is int and x>0 for x in value.values()) and sum(value.values())==expected,
         "E376_bad_trajectory_or_age_scan_count")
    return Counter(value)


def causal_summary(causal):
    scores=causal["scores"]
    exact_fields(scores,{"adapted","own_prior_only"},"E376_undeclared_causal_predictor")
    for scope in scores.values():
        exact_fields(scope,WINDOWS,"E376_causal_window_scope")
        for window,size in WINDOWS.items():
            row=scope[window]
            exact_fields(row,{"mse","rmse","nmse","episodes","labels"},"E376_causal_window_stats")
            need(type(row["episodes"]) is type(row["labels"]) is int and
                 row["episodes"]==EPISODES and row["labels"]==size*EPISODES
                 and all(nonnegative(row[k]) for k in ("mse","rmse","nmse")), "E376_causal_episode_or_target_scan_count")
    rep=causal["representation"]
    errors=rep["teacher_coordinate_mean_square_error"]
    normalized=rep["teacher_coordinate_normalized_error"]
    need(type(rep["observations"]) is int and rep["observations"]==EPISODES*WINDOW_ROWS
         and number(rep["teacher_representation_r2"]) and positive(rep["zero_feature_reference_energy"])
         and all(type(a) is list and len(a)==4 and all(nonnegative(x) for x in a)
                 for a in (errors,normalized)), "E376_normalized_coordinate_geometry")
    return {
        "adapted_late_nmse":scores["adapted"]["late"]["nmse"],
        "own_prior_only_late_nmse":scores["own_prior_only"]["late"]["nmse"],
        "teacher_representation_r2":rep["teacher_representation_r2"],
        "mean_square_error_by_factor":[fsum(errors[:2])/2,fsum(errors[2:])/2],
        "episodes":EPISODES,
        "late_target_labels":WINDOWS["late"]*EPISODES,
        "representation_observations":EPISODES*WINDOW_ROWS,
    }


def validate_terminals(cells_path, prepared, parent, stage_pin):
    """Authenticate the complete closed roster before opening any private score."""
    expected_folders={f"cell-{i:02d}" for i in range(len(CELLS))}
    need(pin(stage_pin) and cells_path.is_dir() and not cells_path.is_symlink()
         and {p.name for p in cells_path.iterdir()}==expected_folders, "E376_exact_50_cell_roster_required")
    checked = {}
    for cell,(seed,arch,arm) in enumerate(CELLS):
        folder=cells_path/f"cell-{cell:02d}"
        score=folder/SCORE_NAME
        need(folder.is_dir() and not folder.is_symlink()
             and {p.name for p in folder.iterdir()}=={TERM_NAME,SCORE_NAME}
             and score.is_file() and not score.is_symlink(), "E376_unexpected_cell_package")
        term,term_pin=read_json(folder/TERM_NAME,max_bytes=250_000)
        exact_fields(term,TERM_FIELDS,"E376_unregistered_terminal_schema")
        need((term["study"],term["status"],term["protocol_sha256"],term["stage_manifest_sha256"])==
             (STUDY,"complete",PROTOCOL,stage_pin)
             and type(term["cell"]) is type(term["seed"]) is int
             and (term["cell"],term["seed"],term["architecture"],term["arm"])==(cell,seed,arch,arm)
             and term["runtime"]==RUNTIME and term["E374_generated_sha256"]==E374_CANARY
             and term["E340_development_sha256"]==E340_DEVELOPMENT and term["E340_preparation_sha256"]==E340_PREPARED
             and term["fit_tape_sha256"]==prepared["roles"]["fit"][str(seed)]["x_sha256"]
             and term["causal_tape_sha256"]==prepared["roles"]["causal_development"]["x_sha256"]
             and term["prior_fitted_checkpoints_or_held_opened"] is False and pin(term["private_scores_sha256"])
             and type(term["updates"]) is type(term["parameters"]) is int
             and term["updates"]==UPDATES and term["parameters"]==PARAMETERS[arch],
             "E376_terminal_scope_custody_or_roster_changed")
        memory(term["allocator"])
        need(all(positive(term[k]) for k in ("wall_s","probe_wall_s","probe_event_s"))
             and term["wall_s"]<=480, "E376_terminal_clocks_or_resource_limit")
        gradient=term["average_selected_gradient"]
        exact_fields(gradient,GRAD_FIELDS,"E376_missing_selected_gradient_telemetry")
        need(all(nonnegative(v) for v in gradient.values()) and gradient["strength"]<=1
             and .25<=gradient["shared_scale"]<=4
             and (arm != NATIVE or gradient["applied_to_stock_encoder_norm_ratio"]==1.),
             "E376_selected_gradient_telemetry_out_of_scope")
        prior=parent["matched_fit_telemetry_aggregate"][f"{seed}/{arch}/{OLD_NATIVE}"]
        parity={str(age):True for age in (AGES if arm==NATIVE else (0,))}
        need(term["native_or_initial_match_ages"]==parity and
             all(x is True for x in term["native_or_initial_match_ages"].values())
             and set(term["cohort"])==set(map(str,AGES)), "E376_native_or_initial_parity_age_scope")
        total=counters(term["engagement"],UPDATES)
        cumulative=Counter()
        ages={}
        last=0
        for age in AGES:
            record=term["cohort"][str(age)]
            exact_fields(record,AGE_FIELDS,"E376_unregistered_cohort_age_schema")
            need(pin(record["weight_tensor_sha256"]) and positive(record["causal_wall_s"])
                 and positive(record["causal_event_s"]), "E376_invalid_causal_clock_or_weight_attestation")
            clock=record["update_clocks"]
            if age:
                exact_fields(clock,{"wall_s","device_s"},"E376_invalid_training_clock_fields")
                need(all(positive(v) for v in clock.values()),"E376_nonpositive_training_clock")
            else:
                need(clock is None,"E376_age_zero_contains_training_clock")
            cnt=counters(record["engagement"],age-last)
            cumulative.update(cnt)
            known=prior["ages"][str(age)]
            if str(age) in parity:
                need(known["new_checkpoint"]["tensor_sha256"]==record["weight_tensor_sha256"],
                     "E376_native_or_initial_weight_fingerprint_changed")
            if age==0:
                need(record["weight_tensor_sha256"]==prepared["paired_init_weight_sha256"][str(seed)][arch],
                     "E376_prepared_paired_initial_weights_changed")
            if arm==NATIVE:
                need(known["causal_development"]==record["causal_development"],
                     "E376_native_causal_cohort_changed")
            ages[str(age)]={**causal_summary(record["causal_development"]),
                "weight_tensor_sha256":record["weight_tensor_sha256"],
                "training_clocks":clock,"causal_wall_s":record["causal_wall_s"],
                "causal_event_s":record["causal_event_s"],"engagement":dict(cnt),
                "engagement_fraction":cnt["engaged"]/(age-last) if age else None}
            last=age
        need(cumulative==total,"E376_per_age_and_total_scan_counts_differ")
        probes=term["probes"]
        if arm==NATIVE:
            need(probes==prior["new_E337_affine_probe"],"E376_native_affine_probe_changed")
        geometry=proof_scope(probes)
        safe={key:term[key] for key in ("parameters","updates","engagement","average_selected_gradient",
             "native_or_initial_match_ages","fit_tape_sha256","causal_tape_sha256","probe_wall_s","probe_event_s",
             "allocator","wall_s")}
        safe.update({"whole_engagement_fraction":total["engaged"]/UPDATES,
                     "tail_engagement_fraction":ages[TAIL]["engagement_fraction"],
                     "cohort_by_age":ages,"final_geometry":geometry,
                     "terminal_sha256":term_pin,"private_score_sha256":term["private_scores_sha256"]})
        checked[seed,arch,arm]=(cell,score,safe)
    return checked


def private_scores(checked, prepared):
    """Authenticate each score under its terminal and recover final published metrics."""
    need(set(checked)==set(CELLS), "E376_complete_terminal_scan_required_before_scores")
    result,denom={},None
    for key,(cell,score,safe) in checked.items():
        row,_=read_json(score,expected=safe["private_score_sha256"],max_bytes=80_000)
        exact_fields(row,{"study","cell","scores","null","late"},"E376_private_schema_changed")
        need(row["study"]==STUDY and type(row["cell"]) is int and row["cell"]==cell,"E376_private_score_roster_changed")
        null=matrix(row["null"],GROUPS)
        errors=matrix(row["scores"],GROUPS)
        late=row["late"]
        need(denominator_hash(null)==prepared["ordered_assessment_teacher_null_sha256"],
             "E376_group_order_or_teacher_energy_not_exact")
        if denom is None:
            denom=null
        need(null==denom,"E376_teacher_null_across_cells_changed")
        need(type(late) is list and len(late)==EPISODES and all(nonnegative(x) for x in late),
             "E376_private_late_episode_scan_count_or_finiteness")
        base=tuple(fsum(row[b] for row in null) for b in (0,1))
        need(all(x>0 for x in base),"E376_vanishing_teacher_denominator")
        r2=tuple(1-fsum(row[b] for row in errors)/base[b] for b in (0,1))
        expected=safe["final_geometry"]["normalized_4"]["joint_affine_r2_by_factor"]
        terminal=safe["cohort_by_age"][TAIL]["adapted_late_nmse"]
        need(all(abs(a-b)<=2e-12 for a,b in zip(r2,expected,strict=True))
             and abs(fsum(late)/EPISODES-terminal)<=2e-12,
             "E376_private_rows_do_not_reproduce_terminal_metrics")
        result[key]=(tuple(late),errors)
    return result,denom


def weighted_mean(row, draw, total):
    return fsum(row[i]*count for i,count in draw)/total


def score_pair(rows, denom, draw):
    sums=tuple(fsum(rows[i][b]*n for i,n in draw) for b in (0,1))
    return tuple(1-err/base for err,base in zip(sums,denom,strict=True))


def floats_for(draw_set, size):
    return tuple((i,1) for i in range(size)) if draw_set is None else draw_set


def arm_array(values, draws_fn, *, per_seed_intervals=False):
    """Share every draw across arms/estimands and keep optimizer seeds fixed."""
    labels=tuple(values)
    keys=tuple(key for key in labels if key not in CONTRASTS)
    is_derived=tuple(key for key in labels if key in CONTRASTS)
    sample={k:[] for k in labels}
    seed_sample={k:{s:[] for s in SEEDS} for k in labels} if per_seed_intervals else {}

    def form(base):
        formed={k:list(base[k]) for k in keys}
        for name in is_derived:
            defined=CONTRASTS[name]
            formed[name]=[fsum(coef*formed[arm][i] for arm,coef in defined) for i in range(len(SEEDS))]
        return formed

    ordinary=form(values)
    for raw in draws_fn:
        row=form(raw)
        for label, result in row.items():
            sample[label].append(fsum(result)/len(SEEDS))
            if per_seed_intervals:
                for seed,val in zip(SEEDS,result,strict=True):
                    seed_sample[label][seed].append(val)
    output={}
    for label,row in ordinary.items():
        boot=sorted(sample[label])
        need(boot and all(number(x) for x in boot), "E376_invalid_paired_bootstrap")
        values_i=dict(zip(SEEDS,row,strict=True))
        entry={
            "mean":fsum(row)/len(SEEDS),
            "fixed_seed_paired_interval_95":[percentile(boot,.025,sorted_input=True),percentile(boot,.975,sorted_input=True)],
            "fixed_seed_paired_interval_90":[percentile(boot,.05,sorted_input=True),percentile(boot,.95,sorted_input=True)],
            "per_seed":{str(s):v for s,v in values_i.items()},
            "positive_seeds":[s for s,v in values_i.items() if v>0],
        }
        if per_seed_intervals:
            entry["per_seed_interval_95"]={str(s):[percentile(r,.025),percentile(r,.975)]
                                           for s,r in seed_sample[label].items()}
        output[label]=entry
    return output


def episode_reduce(tapes, draws):
    def compute(weights_i):
        return {arm:[weighted_mean(tapes[(seed,arm)],weights_i,EPISODES) for seed in SEEDS]
                for arm in ARMS}
    point=compute(floats_for(None,EPISODES))
    return arm_array({**point,**dict.fromkeys(CONTRASTS)},
                     (compute(w) for w in weights(EPISODES,draws,EPISODE_BOOTSTRAP)),
                     per_seed_intervals=True)


def probe_reduce(errors,denom,draws):
    """Compute each factor ratio before taking the per-model weakest factor."""
    def both(weights_i):
        null=tuple(fsum(denom[i][b]*n for i,n in weights_i) for b in (0,1))
        need(all(v>0 for v in null),"E376_resampled_teacher_null_vanished")
        scores={arm:[score_pair(errors[(seed,arm)],null,weights_i) for seed in SEEDS]
                for arm in ARMS}
        return {stat:{arm:[select(pair) for pair in rows] for arm,rows in scores.items()}
                for stat,select in (("first_factor_r2",lambda p:p[0]),("weakest_factor_r2",min))}
    observed=both(floats_for(None,GROUPS))
    # Keep one exact resample per group draw, including ties of which factor is weak.
    draws_both=[both(w) for w in weights(GROUPS,draws,GROUP_BOOTSTRAP)]
    return {stat:arm_array({**point,**dict.fromkeys(CONTRASTS)},(r[stat] for r in draws_both))
            for stat,point in observed.items()}


def strong(effect,require_sign_count=True):
    return bool(effect["mean"]>=HARM and effect["fixed_seed_paired_interval_95"][0]>0
                and (not require_sign_count or len(effect["positive_seeds"])>=FAVORABLE))


def equiv(effect):
    lo,hi=effect["fixed_seed_paired_interval_90"]
    return bool(-EQUIV<lo<=hi<EQUIV)


def architecture_decisions(causal, coverage):
    response=strong(causal[RESPONSE])
    response_seeds=set(causal[RESPONSE]["positive_seeds"])
    fields=(("radial",(RADIAL_ALONE,RADIAL_WITH),(TANGENT_ALONE,TANGENT_WITH)),
            ("tangent",(TANGENT_ALONE,TANGENT_WITH),(RADIAL_ALONE,RADIAL_WITH)))
    components={}
    for kind,own,other in fields:
        seed_sets=[set(causal[name]["positive_seeds"]) for name in own]
        same=set.intersection(*seed_sets)
        effects={name:strong(causal[name],require_sign_count=False) for name in own}
        other_eq={name:equiv(causal[name]) for name in other}
        harm=all(effects.values()) and len(same)>=FAVORABLE
        path=bool(response and coverage and harm and all(other_eq.values()))
        components[kind]={
            "paired_component_additions_clear_magnitude_and_95_interval":effects,
            "same_positive_seed_count":len(same),"same_positive_seeds":sorted(same),
            "also_complete_decrease_harm_positive_seeds_descriptive":sorted(same&response_seeds),
            "complement_effect_intervals_90_strictly_inside_equivalence":other_eq,
            "two_context_harm_and_same_seed_gate":bool(harm),
            "explains_registered_training_harm":path,
        }
    joint=bool(response and coverage and all(x["two_context_harm_and_same_seed_gate"]
                                             for x in components.values()))
    return {"complete_decrease_reproduction":response,
            "each_edited_trajectory_engaged_at_least_20pct":coverage,
            "components":components,"supports_joint_component_harm":joint,
            "same_positive_seeds_across_both_component_paths_descriptive":sorted(
                set(components["radial"]["same_positive_seeds"])&
                set(components["tangent"]["same_positive_seeds"]))}


def scope_summaries(checked, numerical, denominators, draws=RESAMPLES):
    need(set(checked)==set(numerical)==set(CELLS),"E376_no_incomplete_scientific_reduction")
    output={}
    for arch in ARCHES:
        values={(seed,arm):numerical[seed,arch,arm][0] for seed in SEEDS for arm in ARMS}
        errors={(seed,arm):numerical[seed,arch,arm][1] for seed in SEEDS for arm in ARMS}
        causal=episode_reduce(values,draws)
        probes=probe_reduce(errors,denominators,draws)
        edited={f"{seed}/{arm}":checked[seed,arch,arm][2] for seed in SEEDS
                for arm in ARMS if arm!=NATIVE}
        minimum=min(x["whole_engagement_fraction"] for x in edited.values())
        min_tail=min(x["tail_engagement_fraction"] for x in edited.values())
        count_weak=sum(x["whole_engagement_fraction"]<ENGAGEMENT for x in edited.values())
        by_policy={}
        for arm in ARMS:
            by_seed={str(seed):checked[seed,arch,arm][2] for seed in SEEDS}
            by_policy[arm]={"engagement_means_hypothetical_stock_only":arm==NATIVE,
                           "whole_active_updates_by_seed":{s:x["engagement"].get("engaged",0) for s,x in by_seed.items()},
                           "tail_active_updates_by_seed":{s:x["cohort_by_age"][TAIL]["engagement"].get("engaged",0)
                                                          for s,x in by_seed.items()},
                           "whole_updates_per_seed":UPDATES,"tail_updates_per_seed":768}
        output[arch]={
            "development_late_nmse":{"absolute_by_arm":{k:causal[k] for k in ARMS},
                                     "paired_contrasts":{k:causal[k] for k in CONTRASTS}},
            "normalized_four_feature_affine_r2":{name:{
                "absolute_by_arm":{k:series[k] for k in ARMS},
                "paired_contrasts":{k:series[k] for k in CONTRASTS}} for name,series in probes.items()},
            "activity":{"edited_trajectories":len(edited),
                        "minimum_whole_active_fraction":minimum,
                        "minimum_tail_active_fraction_descriptive":min_tail,
                        "whole_trajectories_below_activity_floor_count":count_weak,
                        "tail_trajectories_below_activity_floor_descriptive_count":sum(
                            x["tail_engagement_fraction"]<ENGAGEMENT for x in edited.values()),
                        "tail_segment":{"start_inclusive":768,"stop_exclusive":1536},
                        "per_policy_engagement":by_policy,
                        "whole_trajectories_below_floor":[k for k,v in edited.items()
                                                         if v["whole_engagement_fraction"]<ENGAGEMENT]},
            "decisions":architecture_decisions(causal,minimum>=ENGAGEMENT),
        }
    return output


def authenticate_reducer(here,expected):
    manifest=here/"E376_REDUCER.sha256"
    need(manifest.is_file() and not manifest.is_symlink(), "E376_reducer_manifest_missing")
    raw=manifest.read_bytes()
    need(pin(expected) and digest(raw)==expected,"E376_reducer_manifest_pin_changed")
    required={"PROSPECTIVE_E376.md","reduce_e376.py","fixture_reduce_e376.py","HANDOFF_REDUCER_E376.md","E376_REDUCER_GENERATED.safe.json"}
    seen=set()
    for line in raw.decode("ascii").splitlines():
        hx,name=line.split(maxsplit=1)
        file=here/name
        need(pin(hx) and name in required and name not in seen and file.is_file() and not file.is_symlink()
             and digest(file.read_bytes())==hx, "E376_reducer_manifest_member_changed")
        seen.add(name)
    need(seen==required,"E376_reducer_manifest_not_complete")


def run(args):
    here=Path(__file__).resolve().parent
    authenticate_reducer(here,args.reducer_manifest_sha256)
    need(digest((here/"PROSPECTIVE_E376.md").read_bytes())==PROTOCOL,"E376_frozen_protocol_changed")
    need(args.stage_manifest_sha256==E376_STAGE,"E376_fit_stage_pin_is_not_original")
    prep,parent=frozen_inputs(args.prepared,args.parent_development,args.canary)
    checked=validate_terminals(args.cells,prep,parent,args.stage_manifest_sha256)
    numerical,denominator=private_scores(checked,prep)
    output=scope_summaries(checked,numerical,denominator)
    cells=len(checked)
    decisions={arch:row["decisions"] for arch,row in output.items()}
    receipts={f"{seed}/{arch}/{arm}":row[-1] for (seed,arch,arm),row in checked.items()}
    result={
        "study":STUDY,"status":"complete","protocol_sha256":PROTOCOL,
        "reducer_manifest_sha256":args.reducer_manifest_sha256,"fit_stage_manifest_sha256":args.stage_manifest_sha256,
        "E374_generated_sha256":E374_CANARY,"E340_preparation_sha256":E340_PREPARED,
        "E340_development_sha256":E340_DEVELOPMENT,"E340_causal_tape_sha256":CAUSAL_TAPE,
        "probe_denominator_sha256":NULL_TAPE,
        "all_50_terminals_authenticated_before_any_private_score_opened":True,
        "scan_counts":{"complete_matched_terminals":cells,"private_development_file_count":len(numerical),
                       "ages_per_cell":len(AGES),"counted_optimizer_updates":cells*UPDATES,
                       "causal_development_episodes_per_cell":EPISODES,
                       "final_causal_episode_scores_authenticated":len(numerical)*EPISODES,
                       "all_age_causal_episode_evaluations":cells*len(AGES)*EPISODES,
                       "late_target_tokens_per_episode":WINDOWS["late"],
                       "affine_calibration_groups_per_cell":CALIBRATION,
                       "affine_assessment_groups_per_cell":GROUPS,
                       "affine_probe_paired_groups_authenticated_total":cells*GROUPS,
                       "exact_distinct_original_native_trajectories":len(SEEDS)*len(ARCHES)},
        "bootstrap":{"draws":RESAMPLES,"probe_seed":GROUP_BOOTSTRAP,"episode_seed":EPISODE_BOOTSTRAP,
                     "fixed_seeds":list(SEEDS),"probe_unit":"paired_whole_probe_family",
                     "causal_unit":"paired_ordered_held_closed_development_episode",
                     "shared_draws_across_models_arms_contrasts":True,"seed_resampled":False,
                     "interval_scope":"conditional on fixed training seeds and frozen development laws"},
        "decision_thresholds":{"late_nmse_practical_increase":HARM,"central_paired_interval_95_lower_gt_zero":True,
                               "same_positive_seed_count":FAVORABLE,"strict_complement_interval_90_abs_limit":EQUIV,
                               "trajectory_active_fraction_min":ENGAGEMENT},
        "both_architectures_reproduce_complete_decrease_harm":all(v["complete_decrease_reproduction"]
                                                                 for v in decisions.values()),
        "both_architectures_radial_explanation_passes":all(v["components"]["radial"]["explains_registered_training_harm"]
                                                          for v in decisions.values()),
        "both_architectures_tangent_explanation_passes":all(v["components"]["tangent"]["explains_registered_training_harm"]
                                                           for v in decisions.values()),
        "both_architectures_joint_component_harm":all(v["supports_joint_component_harm"] for v in decisions.values()),
        "conditional_development_results_by_architecture":output,
        "matched_fit_telemetry_aggregate":receipts,
        "prior_fitted_checkpoints_or_held_opened":False,
        "native_dataset_opened":False,"private_scores_or_source_rows_exported":False,
    }
    need(finite_tree(result),"E376_nonfinite_aggregate")
    return result


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("prepared","parent-development","canary","cells","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("stage-manifest-sha256","reducer-manifest-sha256"):
        p.add_argument("--"+name,required=True)
    args=p.parse_args()
    os.umask(0o077)
    need(args.cells.resolve() not in args.output.resolve().parents
         and not args.output.exists() and not args.output.is_symlink(),"E376_aggregate_must_be_new_and_outside_cells")
    obj=run(args)
    payload=(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode("ascii")
    with args.output.open("xb") as out:
        out.write(payload)
        out.flush()
        os.fsync(out.fileno())
    print(digest(payload))


if __name__=="__main__":
    main()
