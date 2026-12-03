"""Pool exact physical eligibility, independent FP32 errors and family inference."""

from collections import Counter

import numpy as np

ARMS = ("native", "kl_refit", "direct_write_fit")
DRAWS = 20_000
BOOTSTRAP_SEED = 711119
TERMINAL_TOL = 2e-4
POST_OV_RMS_LEVER = .001
GUARDS = (
    "zero_extra_score_bias", "exact_native_probability_clone", "complete_original_value_operands",
    "whole_192_logit_issue_replay_exact", "independent_numerical_query_reissue",
    "numerical_and_physical_match_separate", "run_uses_original_fp32_eager_graph",
)
REPORTED_METRICS = (
    "pre_ov_residual_linf", "actual_post_ov_residual_rms", "actual_post_ov_residual_over_calibration_rms",
    "full_logits_linf", "probability_total_variation_from_native",
)


def need(check, reason):
    if not check:
        raise ValueError("e711-" + reason)


def merge(rows, key, axis=0):
    return np.concatenate([r[key] for r in rows], axis=axis)


def metrics(rows, table, key, axis):
    return np.concatenate([r[table][key] for r in rows], axis=axis)


def boxes(array):
    if not len(array):
        return {"n": 0}
    median, p90 = np.quantile(array, [.5, .9], method="linear")
    return {"n": len(array), "min": float(array.min()), "median": float(median), "p90": float(p90),
            "max": float(array.max())}


def paired(values):
    return values.reshape(-1, 2).all(axis=-1)


def site_inputs(rows, stock_rms, families, seed, head):
    need(len(rows) * 8 == families, "complete-original-batch-count")
    for row in rows:
        card = row["technical"]
        need(card["seed"] == seed and card["block"] == 0 and card["head"] == head and card["views"] == 16
             and card["task_labels_or_targets_used"] is False and all(card[k] is True for k in GUARDS)
             and card["exact_kl_fallback_rows"] == int((~row["actual_issue_admitted"]).sum()),
             "independently-validated-batch-attestation")
    logits = merge(rows, "logits", axis=1)
    need(logits.shape == (3, families * 2, 192) and logits.dtype == np.dtype("<f4")
         and np.isfinite(logits).all(), "independent-complete-fp32-logit-contract")
    bitwise = (logits.view("<u4") == logits.view("<u4")[0:1]).all(-1)
    need(np.array_equal(bitwise, merge(rows, "logits_bitwise_native", axis=1)), "independent-bitwise-audit")
    numerical = merge(rows, "numerically_attained")
    issued = merge(rows, "actual_issue_admitted")
    status = merge(rows, "fit_status")
    phys = merge(rows, "physically_attained")
    geometry = merge(rows, "geometry_ok")
    tolerance = merge(rows, "physical_pre_ov_tolerance")
    need(tolerance.shape == (families*2,) and tolerance.dtype == np.dtype("<f8")
         and np.all(tolerance >= 2e-5) and np.isfinite(tolerance).all()
         and np.array_equal(issued, status == 0) and np.all(~issued | numerical),
         "physical-request-and-numeric-match-scopes")
    need(np.array_equal(logits[1, ~issued].view("<u4"), logits[2, ~issued].view("<u4")),
         "independent-exact-fallback-bits")
    all_metrics = {name: metrics(rows, "arm_metrics", name, 1) for name in REPORTED_METRICS}
    need(all(matrix.shape == (3, families*2) and np.isfinite(matrix).all() and np.all(matrix >= 0)
             for matrix in all_metrics.values()), "finite-full-arm-error-metrics")
    expect = np.max(np.abs(logits.astype(np.float64) - logits[0:1].astype(np.float64)), axis=-1)
    need(np.array_equal(expect, all_metrics["full_logits_linf"]), "independent-terminal-error")
    by_arm = (
        (all_metrics["pre_ov_residual_linf"] <= tolerance)
        & (all_metrics["actual_post_ov_residual_rms"] <= POST_OV_RMS_LEVER * stock_rms)
    )
    need(np.array_equal(by_arm[2] & issued, phys)
         and np.array_equal(issued & (all_metrics["pre_ov_residual_linf"][2] <= tolerance),
                            merge(rows, "pre_ov_matched"))
         and np.array_equal(issued & (all_metrics["actual_post_ov_residual_rms"][2] <= POST_OV_RMS_LEVER * stock_rms),
                            merge(rows, "post_ov_matched")), "independent-fp32-attainment-audit")
    results = {
        "geometry_qualified": geometry,
        "numerically_attained": numerical,
        "actual_issue_admitted": issued,
        "direct_physically_attained": phys,
        "kl_physically_attained": by_arm[1],
        "kl_terminal_agreement": expect[1] <= TERMINAL_TOL,
        "direct_terminal_agreement_all_roster": expect[2] <= TERMINAL_TOL,
        "direct_physical_and_terminal_agreement": phys & (expect[2] <= TERMINAL_TOL),
        "kl_physical_and_terminal_agreement": by_arm[1] & (expect[1] <= TERMINAL_TOL),
        "native_direct_terminal_bits_all_roster": bitwise[2],
        "native_direct_terminal_bits_physical_matches": bitwise[2] & phys,
        "positive_radius_certified": merge(rows, "radius_certified"),
        "radius_sufficient": merge(rows, "radius_sufficient"),
    }
    return results, all_metrics, status


def summarize_site(rows, stock_rms, families, seed, head):
    flags, metrics_by_arm, status = site_inputs(rows, stock_rms, families, seed, head)
    qualified = flags["geometry_qualified"]
    scopes = {"all": np.ones_like(qualified, dtype=bool), "geometry_qualified": qualified,
              "physical_direct_matches": flags["direct_physically_attained"]}
    cells = {}
    for scope, admitted in scopes.items():
        cell = {"views": int(admitted.sum()), "both_world_families": int(paired(admitted).sum())}
        cell["view_counts"] = {k: int((v & admitted).sum()) for k, v in flags.items()}
        cell["both_world_family_counts"] = {k: int(paired(v & admitted).sum()) for k, v in flags.items()}
        cell["errors"] = {
            key: {arm: boxes(values[i, admitted]) for i, arm in enumerate(ARMS) if i}
            for key, values in metrics_by_arm.items()
        }
        cells[scope] = cell
    return {
        "seed": seed, "block": 0, "head": head, "calibration_stock_rms": stock_rms,
        "scopes": cells, "status_counts": {str(k): v for k, v in sorted(Counter(map(int, status)).items())},
        "all_controls_passed": True,
    }, {key: paired(value) for key, value in flags.items()}


def matched_inference(roles):
    flags = ("direct_physically_attained", "direct_terminal_agreement_all_roster",
             "direct_physical_and_terminal_agreement")
    baseline = ("kl_physically_attained", "kl_terminal_agreement",
                "kl_physical_and_terminal_agreement")
    arms = np.stack([np.stack([site[key] for key in flags], axis=-1) for site in roles])
    control = np.stack([np.stack([site[key] for key in baseline], axis=-1) for site in roles])
    differences = arms.astype(np.float64) - control
    per_family = differences.mean(axis=0)
    n = len(per_family)
    need(n == 128 and len(roles) == 3, "frozen-family-and-model-count")
    shared = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).multinomial(
        n, np.full(n, 1/n), size=DRAWS)
    ci = np.quantile(shared @ per_family / n, [.025, .975], axis=0, method="linear")
    return {
        "shared_draws": DRAWS, "fixed_seed": BOOTSTRAP_SEED,
        "unit": "both presentation worlds within one whole family",
        "conditional_on_three_fixed_models": True,
        "effects": {name: {"difference": float(per_family[:, i].mean()),
                           "paired_95": [float(endpoint) for endpoint in ci[:, i]],
                           "direct_rate": float(arms[:, :, i].mean()),
                           "kl_refit_rate": float(control[:, :, i].mean())}
                    for i, name in enumerate(flags)},
    }
