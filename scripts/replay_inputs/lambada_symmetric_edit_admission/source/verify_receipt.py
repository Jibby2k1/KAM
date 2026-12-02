"""Check E222's aggregate generated qualification without torch or model access."""
from hashlib import sha256
import json
from math import isfinite, sqrt
from pathlib import Path

P=Path(__file__).resolve().parent


def fp(x):
    return sha256((P/x).read_bytes()).hexdigest()


def check(ok,why):
    if not ok:
        raise ValueError(why)


def main():
    lock=json.loads((P/"LOCK.json").read_text())
    lim=lock["limits"]
    x=json.loads((P/"generated-cpu-receipt.json").read_text())
    assert x["study"]==lock["study"] and x["lock_sha256"]==fp("LOCK.json") and x["protocol_sha256"]==fp("PROTOCOL.md")
    check(x["device_scope"]=="CPU, generated only" and x["native_fill"] is None and not any(
        x[k] for k in ("study_role_map_loaded","native_tokens_loaded","registered_weights_loaded")),"unexpected E222 native scope")
    check(fp("proof-e052/FactorialStateProjection.lean")==lock["e052_proof_sha256"]==x["proof_sha256"]
          and fp("proof-e052/lean-audit.txt")==lock["e052_audit_sha256"],"checked proof scope differs")
    A=x["direct_anticipation"]
    s=A["dyadic_success"]
    check(A["axis_relabeling_preserves_physical_patch"] and s["projected_interaction_coefficient_rms"]==0.
          and s["projected_bf16_cast_max_abs"]==s["rotated_bf16_cast_max_abs"]==0.
          and s["intended_edit_rms"]==s["rotated_intended_edit_rms"]
          and abs(s["rotated_interaction_coefficient_rms"]-sqrt(2)*s["raw_interaction_coefficient_rms"])<1e-15
          and A["purposeful_cast_stop"]["projected_residual_relative_to_raw"]==1.
          and not A["purposeful_cast_stop"]["live_numerical_gate_passed"]
          and A["zero_exact"]["zero_interaction_grid_is_exact_noop"],"generated positive, zero or deliberate stop precursor differs")
    arms=x["tiny_generated_runtime"]
    check(set(arms)=={"pretrained","kam","dot"} and x["procedural_generated_checks_passed"],"tiny reader arm census differs")
    exact=0
    summaries={}
    for name in lock["boundary_roles"]:
        stats=[]
        for arm,report in arms.items():
            check(set(report)==set(lock["boundary_roles"]),"generated fixed boundary census differs")
            r=report[name]
            check(r["no_hook_gather_and_scatter_noop_bits_equal_all_ten"] and r["exact_non_target_bits_all_edits"]
                  and set(r["by_blind_center"])=={"a","b"} and r["all_live_numeric_gates_passed"],"fidelity gate missed")
            future=r["teacher_forcing_future_mutation"]
            check(future["earlier_prediction_bits_equal"] and future["later_base_changes"]>0
                  and all(p["base_gate"] and p["future_mutant_gate"] for p in future["numeric_gate_cross_reference"]),
                  "all-coordinate fixed-prefix causal canary missing")
            exact+=future["edited_branch_early_comparisons"]
            for a in r["by_blind_center"].values():
                intended=a["intended_edit_rms"]
                actual=a["projected_interaction_coefficient_rms"]
                f=a["projected_residual_relative_to_raw"]
                q=a["relative_projection_and_sham_displacement_mismatch"]
                drift=a["largest_relative_displacement_drift_from_intended"]
                largest=max(*(a["projected_intercept_first_second_rms_drift"]+a["rotated_intercept_first_second_rms_drift"]))
                check(all(map(isfinite,(intended,actual,f,q,drift,largest)))
                      and intended==a["raw_interaction_coefficient_rms"]>lim["minimum_live_interaction_rms"]
                      and f==actual/intended<=lim["max_projected_fraction"]
                      and q==abs(a["projected_realized_displacement"]-a["rotated_realized_displacement"])/intended
                      and q<=lim["max_displacement_mismatch_ratio"]
                      and drift<=lim["max_displacement_drift_ratio"]
                      and largest<=intended*lim["max_marginal_and_anchor_drift_ratio"]
                      and a["pointwise_rounding_bound_max_abs_excess"]<=a["planned_effect_tolerance"]
                      and a["live_numerical_gate_passed"],"recorded tiny BF16 gate does not independently reconcile")
                stats.append(a)
        summaries[name]={"tiny_arm_center_cells":len(stats),
                         "max_residual_fraction":max(a["projected_residual_relative_to_raw"] for a in stats),
                         "max_displacement_mismatch_fraction":max(a["relative_projection_and_sham_displacement_mismatch"] for a in stats),
                         "max_projection_bf16_cast_rms":max(a["projected_bf16_cast_rms"] for a in stats)}
    check(exact==96 and x["tiny_all_live_numeric_gates_passed"]
          and x["generated_native_continuation_status"]=="registered_gpu_generated_admission_required",
          "generated-only qualification status missed or native scope opened")
    print(json.dumps({"study":"E222","receipt_sha256":fp("generated-cpu-receipt.json"),
                      "exact_edited_earlier_comparisons":exact,"by_boundary":summaries,"native_fill":None},sort_keys=True))


if __name__=="__main__":
    main()
