"""Generated model-hook, exact replay and attribution controls for E269."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from fisher_core import need
from precision_core import baseline_controls, derivative_controls, score_panel
from probe_e262 import fixed_geometry
from probe_e269 import HERE, design, signed_decisions
from rounding_e269 import CENTRAL, CLEAN, CURVE, EVEN, FACTORIAL, NATIVE, REMAINDER, attribution, factorial_panel, site_controls
from run_e249 import build, import_model, param_pin, write


def generated_decisions(lock):
    def metric(fisher, even):
        return {CENTRAL: fisher, EVEN: even, CURVE: fisher + even + .01, REMAINDER: .01, "signed_nll_benefit": fisher / 100}

    def case(native=3.1, attention=2.3):
        values = {
            "none": metric(1.1, .10), CLEAN: metric(1., .09), NATIVE: metric(native, .90),
            "attention_out": metric(attention, .40), "final_logits": metric(.8, .20), "both": metric(2.5, .55),
        }
        return {"lane_matched_covariance_metrics": values, "attribution": attribution(values, values, 1., lock)}

    positive, overshoot, negative, cold = case(), case(attention=7.), case(native=.40, attention=.60), case(native=1.12)
    p = positive["attribution"]
    modes = p["mode_recovery"]
    need(modes["attention_out"]["explains_registered_central_gap"] is True
         and modes["final_logits"]["explains_registered_central_gap"] is False
         and modes["both"]["explains_registered_central_gap"] is True
         and abs(modes["attention_out"]["absolute_central_gap_recovered_fraction"] - .6) < 1e-12
         and abs(modes["attention_out"]["signed_midpoint_residual_fraction"] - .625) < 1e-12
         and abs(sum(p["native_central_excess_budget_fraction_of_native_minus_jvp"].values()) - 1.) < 1e-12
         and abs(sum(p["fraction_of_native_symmetric_kl_excess"].values()) - 1.) < 1e-12,
         "declared Fisher and midpoint decompositions fail the positive case")
    need(overshoot["attribution"]["mode_recovery"]["attention_out"]["explains_registered_central_gap"] is False
         and negative["attribution"]["mode_recovery"]["attention_out"]["explains_registered_central_gap"] is True
         and cold["attribution"]["eligible_normalized_central_gap"] is False,
         "signed gap overshoot, negative gap, or practical identification limit failed")

    def flags(records):
        return [{"seed": seed, "diagnostic": {"directions": {d: {
                 "radii": [{"theta": r, **case} for r, case in zip(lock["radii"], record, strict=True)]}
                 for d in lock["directions"]}}} for seed, record in zip(lock["seeds"], records, strict=True)]

    first = signed_decisions(flags([(positive, positive), (positive, positive), (negative, negative)]), lock)
    opposite = signed_decisions(flags([(positive, positive), (negative, negative), (positive, negative)]), lock)
    need(first["attention_out"]["same_two_seeds_both_directions_stable_and_passed"] is True
         and opposite["attention_out"]["same_two_seeds_both_directions_stable_and_passed"] is False,
         "same-signed two-seed requirement did not separate repeated and crossing effects")
    return {"registered_positive_negative_overshoot_and_low_gap_cases": True,
            "telescoping_fisher_and_symmetric_midpoint_budgets": True,
            "same_signed_and_both_radius_logic": True}


def actual_generated(history, history_manifest, lock, inherited, original):
    cfg_path = HERE / "FIT_CONFIG_E243.json"
    from custody_e249 import read_json
    cfg = read_json(cfg_path, inherited["fit_config_sha256"])
    legacy = import_model(history, history_manifest, cfg)
    model, opt, _ = build(legacy, cfg, inherited["arm"], inherited["seeds"][0], device="cpu")
    del opt
    model.eval()
    before = param_pin(model)
    raw = np.random.default_rng(lock["generated_seed"]).integers(0, 256, (2, cfg["physical_row_bytes"]), dtype=np.uint8)
    x, y = (torch.from_numpy(t.copy()).long() for t in (raw[:, :-1], raw[:, 1:]))
    pos, noise = fixed_geometry(x, cfg, original, inherited)
    _, _, _, base, _, _ = baseline_controls(model, x, pos)
    controls = site_controls(model, x, pos, base, base[1])
    ad = derivative_controls(model, x, pos, noise, inherited)
    ref = score_panel(model, x, y, pos, noise, original, inherited)
    result = factorial_panel(model, x, y, pos, noise, original, inherited, lock, ref)
    need(result["same_e262_benchmark_exact"] is True and param_pin(model) == before, "CPU source-authenticated scaffold changed")
    need(all(len(result["directions"][d]["radii"]) == 2 for d in lock["directions"]), "generated radius scope changed")
    return {"model_shape": [len(x), x.shape[-1], len(pos)], "actual_hook_checks": controls,
            "math_jvp_controls": ad, "exact_instrumented_fp32_and_bf16_cpu_benchmark_replay": True,
            "all_original_parameters_intact": True}


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = ArgumentParser(description=__doc__)
    for name in ("history", "history-manifest", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    lock, inherited, original, _ = design()
    print("E269 generated CPU fixture", write(a.output, {"study": lock["study"], "generated_only": True,
          "factorial": list(FACTORIAL), "numerical_guards": generated_decisions(lock),
          "actual_model": actual_generated(a.history, a.history_manifest, lock, inherited, original)}))
