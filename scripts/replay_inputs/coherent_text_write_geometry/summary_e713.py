"""Source-local pooled statistics from the fixed TinyStories score-to-write crossover."""
from collections import Counter
import math

import numpy as np

DRAW_SEED = 713119
DRAWS = 20_000
ARMS = ("stock", "tilted", "dot_refit", "affine_tilted", "affine_refit")
TIERS = ("kl_at_least_point001", "kl_and_write", "kl_write_and_final_logit")
SCORING = (
    "stock_energy_rms", "residual_energy_variance", "residual_energy_fraction", "residual_value_variation",
    "local_alignment_squared", "predicted_local_kl", "tangent_write_l2_per_unit_dose", "kl_tilted_dot_refit",
    "kl_tilted_stock", "kl_closure_abs_error", "max_normalized_key_moment_error", "max_probability_mass_error",
    "finite_write_over_tv_value_diameter", "finite_probability_tv", "finite_pre_ov_theory_l2",
    "finite_affine_pre_ov_theory_l2", "radial_identity_anchored_error", "tangent_check_abs_error_l2",
    "tangent_check_cosine",
)
COMPARISONS = ("tilted_minus_dot_refit", "affine_tilted_minus_affine_refit")
STATS = ("actual_pre_ov_l2", "actual_post_ov_rms", "centered_logit_rms", "full_logit_linf",
         "symmetric_predictive_kl", "post_ov_independent_linear_linf")


def need(test, code):
    if not test:
        raise ValueError("e713-" + code)


def boxes(values):
    values = np.asarray(values, dtype="<f8")
    need(np.isfinite(values).all(), "finite-pool-metrics")
    if not len(values):
        return {"n": 0}
    percentiles = np.quantile(values, [.5, .9], method="linear")
    return {"n": len(values), "mean": float(values.mean()), "median": float(percentiles[0]),
            "p90": float(percentiles[1]), "max": float(values.max())}


def model_data(rows, n, scale, model):
    need(len(rows) * 16 == n and math.isfinite(scale) and scale > 0, "fixed-role-denominator-and-head-scale")
    diagnostic = [row for batch in rows for row in batch["row_diagnostics"]]
    ready = np.concatenate([item["fit_complete"] for item in rows])
    scores = np.concatenate([item["logits"] for item in rows], axis=1)
    need(ready.dtype == np.dtype("bool") and ready.shape == (n,) and len(diagnostic) == n
         and np.array_equal(ready, np.array([x["status"] == "complete" for x in diagnostic]))
         and scores.dtype == np.dtype("<f4") and scores.shape == (5,n,256) and np.isfinite(scores).all(),
         "complete-role-score-and-numerical-contract")
    need(np.all(scores[:, ~ready].view("<u4") == scores[:1, ~ready].view("<u4")),
         "independent-unresolved-stock-parity")
    stock_head_rms = boxes(np.concatenate([item["stock_ov_rms"] for item in rows]))
    tilt = [item["comparisons"]["tilted_minus_dot_refit"] for item in rows]
    release = {}
    for key in COMPARISONS:
        counters = [item["comparisons"][key] for item in rows]
        release[key] = {
            name: boxes(np.concatenate([x[name] for x in counters])) for name in STATS
        }
        release[key]["same_top1"] = int(np.concatenate([x["top1_same"] for x in counters]).sum())
        release[key]["any_support_set_changed"] = int((np.concatenate(
            [x["support_set_changed_layers"] for x in counters]) > 0).sum())
        release[key]["any_ordered_route_changed"] = int((np.concatenate(
            [x["ordered_route_changed_layers"] for x in counters]) > 0).sum())
    write = np.concatenate([x["actual_post_ov_rms"] for x in tilt])
    score = np.concatenate([x["centered_logit_rms"] for x in tilt])
    kl = np.asarray([x.get("kl_tilted_dot_refit", 0.) for x in diagnostic], dtype="<f8")
    lv0 = ready & (kl >= .001)
    lv1 = lv0 & (write >= .01 * scale)
    lv2 = lv1 & (score >= .001)
    tier = np.stack((lv0, lv1, lv2))
    metrics = {name: boxes([x[name] for x in diagnostic if x.get(name) is not None]) for name in SCORING}
    return {
        "seed": model[0], "architecture": model[1], "site": [0,0,127], "views": n,
        "fit_complete": int(ready.sum()), "stock_ov_rms_reference": scale,
        "numerical_floor_passed": int(ready.sum()) * 100 >= 95 * n,
        "physical_direction_score_then_write_then_output": {k: int(row.sum()) for k, row in zip(TIERS, tier)},
        "diagnostics": metrics, "comparisons": release, "stock_ov_rms": stock_head_rms,
        "fit_unresolved_reasons": dict(sorted(Counter(x["reason"] for x in diagnostic if x["status"] != "complete").items())),
        "max_original_vs_math_logit_error": max(item["technical"]["default_vs_reference_max_logit_error"] for item in rows),
    }, scores, tier


def summarize_tiers(value):
    need(value.shape == (6,3,128) and value.dtype == np.dtype("bool"), "held-six-fixed-model-tiers")
    draws = np.random.Generator(np.random.PCG64(DRAW_SEED)).multinomial(
        128, np.full(128, 1/128), size=DRAWS)
    return {
        "draws": DRAWS, "seed": DRAW_SEED, "paired_whole_story_draws": True,
        "conditional_on_six_fixed_models": True,
        "tier_by_architecture": {
            name: {tier: {"rate": float(group.mean(axis=(0,2))[j]),
                          "paired_95": np.quantile((draws @ group.mean(axis=0).T / 128)[:,j], [.025,.975],
                                                  method="linear").tolist()}
                   for j,tier in enumerate(TIERS)}
            for name,group in (("all_models",value), ("T-KAM-F", value[::2]), ("T-WIDE",value[1::2]))
        },
    }


def next_byte_summary(values, labels):
    need(values.shape == (6,5,128,256) and values.dtype == np.dtype("<f4") and np.isfinite(values).all()
         and labels.shape == (128,) and labels.dtype == np.dtype("uint8"), "local-exact-held-next-byte-arrays")
    words = values.astype("<f8")
    maxword = words.max(axis=-1,keepdims=True)
    centered = words - maxword
    log_z = np.log(np.exp(centered).sum(axis=-1))
    indices = labels[None,None,:,None]
    loss = log_z - np.take_along_axis(centered,indices,axis=-1)[...,0]
    correct = words.argmax(axis=-1) == labels
    return {
        arm: {"equal_model_mean_nll": float(loss[:,i].mean()),
              "equal_model_mean_bits_per_byte": float(loss[:,i].mean() / math.log(2)),
              "mean_accuracy": float(correct[:,i].mean()),
              "nll_by_fixed_model": loss[:,i].mean(axis=-1).tolist(),
              "one_byte_ce_is_descriptive": True}
        for i,arm in enumerate(ARMS)
    }
