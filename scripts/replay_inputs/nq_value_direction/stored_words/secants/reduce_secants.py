"""Owner-only scalar reduction for the fixed 16-article FP32 secant diagnostic."""

import math

import numpy as np

import reader_metric_statistics as stats
from secant_path import ARMS, BANKS, HOSTS, SIGNS, DENOMINATOR, TICKS, PARTS, COMPONENTS


SEEDS, WIDTHS = stats.SEEDS, stats.WIDTHS
DRAW_COUNT, BOOTSTRAP_SEED = 20_000, 913929
METRICS = (*COMPONENTS, "represented_vjp", "likelihood_minus_vjp")
STUDY = "kam-nq-stored-fp32-secant-diagnostic-v1"
require = stats.require


def read_point(point, tick, stock):
    require(stats.exact_keys(point, ("tick", "effects", "represented_vjp", "endpoint_components",
                                     "max_per_token_decomposition_error"))
            and type(point["tick"]) is int and point["tick"] == tick
            and stats.exact_keys(point["effects"], COMPONENTS)
            and stats.exact_keys(point["represented_vjp"], PARTS)
            and stats.exact_keys(point["endpoint_components"], ("stock", *SIGNS))
            and stats.finite(point["max_per_token_decomposition_error"])
            and point["max_per_token_decomposition_error"] >= 0., "fixed scalar secant record is incomplete")
    endpoints = point["endpoint_components"]
    require(endpoints["stock"] == stock, "secant stock anchor changed across scales")
    for declared in endpoints.values():
        require(stats.exact_keys(declared, COMPONENTS) and all(stats.finite(x) for x in declared.values())
                and declared["log_likelihood"] <= 0.
                and math.isclose(declared["gold_logit"]-declared["logsumexp"], declared["log_likelihood"],
                                 rel_tol=2e-11, abs_tol=2e-11), "scalar component arithmetic does not close")
    values = []
    for part in PARTS:
        margins = []
        for name in COMPONENTS:
            anchor, a, b = (endpoints[key][name] for key in ("stock", *SIGNS))
            wanted = (a-b)/2. if part == "odd" else (a-anchor)/2.+(b-anchor)/2.
            require(stats.exact_keys(point["effects"][name], PARTS)
                    and stats.finite(point["effects"][name][part])
                    and stats.same_float(point["effects"][name][part], wanted),
                    "scalar secant margin does not reproduce stored endpoint components")
            margins.append(wanted)
        vjp = point["represented_vjp"][part]
        require(stats.finite(vjp) and math.isclose(margins[1]-margins[2], margins[0], rel_tol=2e-11, abs_tol=2e-11),
                "likelihood response does not equal the component response difference")
        values.append([*margins, float(vjp), margins[0]-float(vjp)])
    if tick == 0:
        require(all(value == 0. for item in values for value in item), "the stock anchor acquired a nonzero edit")
    return values


def read_fit(rows, roster):
    stats.checked_roster(roster)
    require(type(rows) is list and len(rows) == len(roster), "fixed source roster is incomplete")
    shape = (len(roster), len(ARMS), len(BANKS), len(HOSTS), len(TICKS), len(PARTS), len(METRICS))
    measurements = np.empty(shape, dtype=np.float64)
    for index, (row, fixed) in enumerate(zip(rows, roster, strict=True)):
        require(stats.exact_keys(row, ("id", "width", "cells")) and row["id"] == fixed["id"]
                and row["width"] == fixed["width"] and stats.exact_keys(row["cells"], ARMS),
                "secant fit changed the original engineering scope")
        host_stocks = {}
        for ai, arm in enumerate(ARMS):
            banks = row["cells"][arm]
            require(stats.exact_keys(banks, BANKS), "witness and editorial cannot share a record")
            for bi, bank in enumerate(BANKS):
                hosts = banks[bank]
                require(stats.exact_keys(hosts, HOSTS), "secant host order is incomplete")
                for hi, host in enumerate(HOSTS):
                    points = hosts[host]
                    require(type(points) is list and len(points) == len(TICKS), "some secant values are unavailable")
                    stock = points[0]["endpoint_components"]["stock"]
                    require(host_stocks.setdefault(host, stock) == stock,
                            "stock likelihood and components changed by arm or bank")
                    for vi, (point, tick) in enumerate(zip(points, TICKS, strict=True)):
                        measurements[index, ai, bi, hi, vi] = read_point(point, tick, stock)
    require(np.isfinite(measurements).all(), "nonfinite scalar secant matrix")
    return measurements


def fit_scale_summary(cells, indices, draws):
    out = {}
    for age, tick in enumerate(TICKS):
        item = out[str(tick)] = {}
        for ti, part in enumerate(PARTS):
            matrix = cells[:, :, age, ti]
            item[part] = {name: stats._point(matrix[:, :, mi], indices) for mi, name in enumerate(METRICS)}
            if tick:
                factor = DENOMINATOR/tick
                item[part]["likelihood_per_unit_t"] = stats._point(matrix[:, :, 0]*factor, indices)
                item[part]["represented_vjp_per_unit_t"] = stats._point(matrix[:, :, 3]*factor, indices)
                item[part]["likelihood_minus_vjp_per_unit_t"] = stats._point(matrix[:, :, 4]*factor, indices)
                item[part]["gold_logit_per_unit_t"] = stats._point(matrix[:, :, 1]*factor, indices)
                item[part]["logsumexp_per_unit_t"] = stats._point(matrix[:, :, 2]*factor, indices)
                if draws is not None and part == "odd":
                    item[part]["likelihood_minus_vjp_per_unit_t"] = stats._pointwise(
                        matrix[:, :, 4]*factor, indices, draws,
                    )
    return out


def reduce_complete(roster, by_fit):
    checked = stats.checked_fits(by_fit)
    dense = np.stack([read_fit(checked[fit], roster) for fit in SEEDS], axis=1)
    # Whole-article matrices retain fixed donor fits. Opposite hosts enter as paired repeats.
    paired = dense.mean(axis=4)
    groups = tuple(np.flatnonzero(np.array([item["width"] > 4096 for item in roster]) == bool(i))
                   for i in range(2))
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = tuple(rng.integers(0, len(group), size=(DRAW_COUNT, len(group))) for group in groups)
    report = {}
    for arm, cells in zip(ARMS, np.moveaxis(paired, 2, 0), strict=True):
        vals_w, vals_c = cells[:, :, 0], cells[:, :, 1]
        report[arm] = {
            "W": fit_scale_summary(vals_w, groups, None), "C": fit_scale_summary(vals_c, groups, None),
            "W_minus_C": fit_scale_summary(vals_w-vals_c, groups, None),
        }
    gap = paired[:, :, ARMS.index("oracle_full")] - paired[:, :, ARMS.index("oracle_span")]
    contrasts = {
        "W": fit_scale_summary(gap[:, :, 0], groups, draws), "C": fit_scale_summary(gap[:, :, 1], groups, draws),
        "W_minus_C": fit_scale_summary(gap[:, :, 0]-gap[:, :, 1], groups, draws),
    }
    tiny_a, tiny_b = TICKS[1:3]
    by_bank = {}
    for name, values in zip(BANKS, np.moveaxis(gap, 2, 0), strict=True):
        error = values[:, :, TICKS.index(tiny_a), 0, 4]*(DENOMINATOR/tiny_a)
        error -= values[:, :, TICKS.index(tiny_b), 0, 4]*(DENOMINATOR/tiny_b)
        by_bank[name] = stats._pointwise(error, groups, draws)
    # Compute absolute discrepancies before averaging hosts or comparing rays.
    # This prevents cancellation from looking like numerical agreement near zero.
    local = {}
    for arm_index, arm in enumerate(ARMS):
        local[arm] = {}
        for bank_index, bank in enumerate(BANKS):
            first, second = (dense[:, :, arm_index, bank_index, :, TICKS.index(tick)]*(DENOMINATOR/tick)
                             for tick in (tiny_a, tiny_b))
            unit = dense[:, :, arm_index, bank_index, :, -1]
            local[arm][bank] = local_agreement(first, second, unit, groups)
    return {
        "study": STUDY, "articles_by_width": dict.fromkeys(WIDTHS, 8), "fixed_fits": list(SEEDS),
        "tick_denominator": DENOMINATOR, "ticks": list(TICKS), "arms": list(ARMS),
        "units": "nats or logit units per supplied answer token",
        "by_arm": report, "full_minus_span": contrasts,
        "smallest_two_scale_odd_remainder_per_unit_t_difference": by_bank,
        "near_zero_host_absolute_agreement": local,
        "paired_bootstrap": {"draws": DRAW_COUNT, "seed": BOOTSTRAP_SEED,
                             "unit": "whole article within two fixed width bands", "intervals": "pointwise"},
        "finite_response_chart_only": True, "individual_scores_exported": False, "held_role_opened": False,
        "scoring_authorized_for_fresh_role": False, "gradient_recomputed": False,
    }


def local_agreement(first, second, unit, groups):
    def summarize(cells):
        return stats._point(np.abs(cells).mean(axis=2), groups)

    return {part: {
        "observed_at_1_over_256_minus_1_over_128": summarize(first[..., i, 0]-second[..., i, 0]),
        "observed_minus_represented_vjp_at_1_over_256": summarize(first[..., i, 4]),
        "observed_minus_represented_vjp_at_1_over_128": summarize(second[..., i, 4]),
        "represented_vjp_minus_unit_ray_vjp_at_1_over_256": summarize(first[..., i, 3]-unit[..., i, 3]),
        "represented_vjp_minus_unit_ray_vjp_at_1_over_128": summarize(second[..., i, 3]-unit[..., i, 3]),
    } for i, part in enumerate(PARTS)}
