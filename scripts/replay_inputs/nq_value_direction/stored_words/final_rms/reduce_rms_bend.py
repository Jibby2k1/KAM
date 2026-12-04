"""Pair frozen articles and distinguish terminal readout contributions."""

import math

import numpy as np

from final_rms_bend import COMPONENTS, TICKS
import reader_metric_statistics as stats
from secant_path import ARMS, BANKS, DENOMINATOR, HOSTS, SIGNS


STUDY = "kam-nq-final-rms-bend-v1"
DRAW_COUNT, BOOTSTRAP_SEED = 20_000, 913931
PRIMARY = COMPONENTS[:3]
require = stats.require


def read_fit(rows, roster):
    stats.checked_roster(roster)
    require(type(rows) is list and len(rows) == len(roster), "original engineering source roster is incomplete")
    shape = (len(roster), len(ARMS), len(BANKS), len(HOSTS), len(TICKS)-1, len(SIGNS), len(COMPONENTS))
    array = np.empty(shape, dtype=np.float64)
    for ci, (cell, original) in enumerate(zip(rows, roster, strict=True)):
        require(stats.exact_keys(cell, ("id", "width", "cells")) and original["id"] == cell["id"]
                and original["width"] == cell["width"] and stats.exact_keys(cell["cells"], ARMS),
                "RMS private tape changed the registered case or ray")
        for ai, arm in enumerate(ARMS):
            banks = cell["cells"][arm]
            require(stats.exact_keys(banks, BANKS), "the original witness and control banks are required")
            for bi, bank in enumerate(BANKS):
                hosts = banks[bank]
                require(stats.exact_keys(hosts, HOSTS), "two original host layouts are required")
                for hi, host in enumerate(HOSTS):
                    points = hosts[host]
                    require(type(points) is list and len(points) == len(TICKS)-1, "missing fixed fourth-scale assay")
                    for ti, (tick, point) in enumerate(zip(TICKS[1:], points, strict=True)):
                        require(stats.exact_keys(point, ("tick", "arms")) and type(point["tick"]) is int
                                and tick == point["tick"] and stats.exact_keys(point["arms"], SIGNS),
                                "the exact registered signed scales are required")
                        for si, sign in enumerate(SIGNS):
                            response = point["arms"][sign]
                            require(stats.exact_keys(response, COMPONENTS) and all(stats.finite(x) for x in response.values()),
                                    "malformed or nonfinite RMS components")
                            row = np.array([response[name] for name in COMPONENTS], dtype=np.float64)
                            require(math.isclose(math.fsum(row[1:]), row[0], rel_tol=4e-11, abs_tol=4e-11),
                                    "RMS components do not close to the authentic gold logit")
                            array[ci, ai, bi, hi, ti, si] = row
    return array


def curve(data, widths):
    baseline = data[:, :, 0]
    return {str(tick): {
        "by_component": {name: stats._point(data[:, :, i, j], widths) for j, name in enumerate(COMPONENTS)},
        "change_from_1_over_256": {name: stats._point(data[:, :, i, j]-baseline[:, :, j], widths)
                                    for j, name in enumerate(COMPONENTS)},
    } for i, tick in enumerate(TICKS[1:])}


def simultaneous(data, widths):
    require(data.shape == (16, 3, len(PRIMARY)), "incorrect paired primary interval shape")
    per_article = data.mean(axis=1)
    means = per_article.mean(axis=0)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    resampled = np.concatenate(tuple(indices[rng.integers(0, len(indices), size=(DRAW_COUNT, len(indices)))]
                                     for indices in widths), axis=1)
    replicate = per_article[resampled].mean(axis=1)
    max_error = np.abs(replicate-means).max(axis=1)
    critical = float(np.quantile(max_error, .95))
    return {name: {**stats._point(data[:, :, j], widths),
                   "simultaneous_paired_ci95": [float(means[j]-critical), float(means[j]+critical)]}
            for j, name in enumerate(PRIMARY)}


def reduce_complete(roster, fit_rows):
    bands = stats.checked_roster(roster)
    widths = tuple(np.flatnonzero(np.array(list(bands.values())) == i) for i in range(len(stats.WIDTHS)))
    fits = stats.checked_fits(fit_rows)
    dense = np.stack([read_fit(fits[seed], roster) for seed in stats.SEEDS], axis=1)
    # The same article, fit, host, ray and bank enters each dose before contrasts.
    # Score arithmetic against stock has already happened within each supplied token row.
    ticks = np.array(TICKS[1:], dtype=np.float64)
    odd = (dense[..., 0, :]-dense[..., 1, :])*(DENOMINATOR/(2.*ticks[:, None]))
    pair_means = odd.mean(axis=4)
    full_minus_span = pair_means[:, :, ARMS.index("oracle_full")]-pair_means[:, :, ARMS.index("oracle_span")]
    by_arm = {}
    for ai, arm in enumerate(ARMS):
        w, c = (pair_means[:, :, ai, BANKS.index(bank)] for bank in BANKS)
        by_arm[arm] = {"W": curve(w, widths), "C": curve(c, widths), "W_minus_C": curve(w-c, widths)}
    w, c = (full_minus_span[:, :, BANKS.index(bank)] for bank in BANKS)
    bend = w[:, :, -1, :len(PRIMARY)]-w[:, :, 0, :len(PRIMARY)]
    rounding = {}
    for ai, arm in enumerate(ARMS):
        rounding[arm] = {}
        for bi, bank in enumerate(BANKS):
            rounding[arm][bank] = {
                str(tick): {COMPONENTS[k]: {
                    "mean_absolute_across_hosts": stats._point(np.abs(odd[:, :, ai, bi, :, ti, k]).mean(axis=2), widths),
                    "max_absolute_over_96_host_fit_cells": float(np.abs(odd[:, :, ai, bi, :, ti, k]).max()),
                } for k in range(3, 5)} for ti, tick in enumerate(TICKS[1:])}
    return {"study": STUDY, "articles_by_width": dict.fromkeys(stats.WIDTHS, 8), "fixed_fits": list(stats.SEEDS),
            "tick_denominator": DENOMINATOR, "ticks": list(TICKS), "arms": list(ARMS),
            "by_arm": by_arm, "full_minus_span": {"W": curve(w, widths), "C": curve(c, widths),
                                                   "W_minus_C": curve(w-c, widths)},
            "W_full_minus_span_primary_bend": simultaneous(bend, widths),
            "absolute_rounding_diagnostics": rounding,
            "units": "signed half-difference of gold logit change per supplied target token per unit t",
            "bootstrap": {"draws": DRAW_COUNT, "seed": BOOTSTRAP_SEED, "family": list(PRIMARY),
                          "method": "paired whole-article stratum bootstrap with maximum absolute error"},
            "scoped_development_only": True, "held_role_opened": False, "individual_scores_exported": False,
            "gradient_recomputed": False, "fresh_role_authorized": False}


def aggregate_parity(report, sealed):
    def flat(obj):
        return (obj["mean"], *(obj["by_fit"][str(seed)] for seed in stats.SEEDS),
                *(obj["by_width"][width] for width in stats.WIDTHS))

    def score_matches(analyzed, prior):
        for bank in (*BANKS, "W_minus_C"):
            for tick in map(str, TICKS[1:]):
                new = analyzed[bank][tick]["by_component"]["gold_logit"]
                old = prior[bank][tick]["odd"]["gold_logit_per_unit_t"]
                require(all(math.isclose(y, x, rel_tol=1e-11, abs_tol=1e-11) for y, x in zip(flat(new), flat(old), strict=True)),
                        "released exact gold-logit secants do not match the prior aggregate")

    for arm in ARMS:
        score_matches(report["by_arm"][arm], sealed["by_arm"][arm])
    score_matches(report["full_minus_span"], sealed["full_minus_span"])
