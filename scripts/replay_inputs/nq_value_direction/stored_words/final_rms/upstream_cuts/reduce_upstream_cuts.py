"""Group the registered residual telescope and retain article-level pairing."""

import math

import numpy as np

from final_rms_bend import TICKS
import reader_metric_statistics as stats
from residual_telescope import GROUPS, LAYERS, TERMS
from secant_path import ARMS, BANKS, DENOMINATOR, HOSTS, SIGNS


STUDY = "kam-nq-rms-upstream-cuts-v1"
DRAW_COUNT, BOOTSTRAP_SEED = 20_000, 913933
PRIMARY = (*GROUPS, *TERMS[:2])
require = stats.require


def read_fit(rows, roster):
    stats.checked_roster(roster)
    require(type(rows) is list and len(rows) == len(roster), "original engineering articles cannot be omitted")
    base_shape = (len(roster), len(ARMS), len(BANKS), len(HOSTS), len(TICKS)-1, len(SIGNS))
    groups = np.empty((*base_shape, len(GROUPS), len(TERMS)), dtype=np.float64)
    fixed = np.empty(base_shape, dtype=np.float64)
    for ci, (cell, enrolled) in enumerate(zip(rows, roster, strict=True)):
        require(stats.exact_keys(cell, ("id", "width", "cells")) and cell["id"] == enrolled["id"]
                and cell["width"] == enrolled["width"] and stats.exact_keys(cell["cells"], ARMS),
                "upstream tape changed registered engineering source membership")
        for ai, arm in enumerate(ARMS):
            banks = cell["cells"][arm]
            require(stats.exact_keys(banks, BANKS), "missing registered witness or editorial bank")
            for bi, bank in enumerate(BANKS):
                hosts = banks[bank]
                require(stats.exact_keys(hosts, HOSTS), "missing one of the two original host layouts")
                for hi, host in enumerate(HOSTS):
                    points = hosts[host]
                    require(type(points) is list and len(points) == len(TICKS)-1, "registered signed scales changed")
                    for ti, (tick, point) in enumerate(zip(TICKS[1:], points, strict=True)):
                        require(stats.exact_keys(point, ("tick", "arms")) and type(point["tick"]) is int
                                and tick == point["tick"] and stats.exact_keys(point["arms"], SIGNS), "signed dose mismatch")
                        for si, sign in enumerate(SIGNS):
                            f, terms = read_point(point["arms"][sign])
                            fixed[ci, ai, bi, hi, ti, si] = f
                            groups[ci, ai, bi, hi, ti, si] = terms
    return fixed, groups


def read_point(point):
    require(stats.exact_keys(point, ("fixed_stock_denominator", "groups"))
            and stats.finite(point["fixed_stock_denominator"]) and stats.exact_keys(point["groups"], GROUPS),
            "malformed scalar residual point")
    values = []
    for name in GROUPS:
        parts = point["groups"][name]
        require(stats.exact_keys(parts, TERMS) and all(stats.finite(x) for x in parts.values()), "missing or nonfinite sublayer term")
        values.append([parts[key] for key in TERMS])
    fixed = point["fixed_stock_denominator"]
    require(math.isclose(math.fsum(x for row in values for x in row), fixed, rel_tol=3e-11, abs_tol=3e-11),
            "block groups fail to reconstruct exact predecessor terminal projection")
    return fixed, values


def point_summary(g, f, bands):
    sums = g.sum(axis=2)
    return {
        "terminal_projection": stats._point(f, bands),
        "by_group": {group: {
            "total": stats._point(g[:, :, i].sum(axis=-1), bands),
            "sublayers": {term: stats._point(g[:, :, i, j], bands) for j, term in enumerate(TERMS)},
        } for i, group in enumerate(GROUPS)},
        "all_layers": {term: stats._point(sums[:, :, j], bands) for j, term in enumerate(TERMS)},
    }


def curve(groups, fixed, bands):
    return {str(tick): {"secant": point_summary(groups[:, :, i], fixed[:, :, i], bands),
                        "bend_from_1_over_256": point_summary(groups[:, :, i]-groups[:, :, 0],
                                                             fixed[:, :, i]-fixed[:, :, 0], bands)}
            for i, tick in enumerate(TICKS[1:])}


def simultaneous(groups, bands):
    grouped = groups.sum(axis=-1)
    by_type = groups.sum(axis=2)[:, :, :2]
    joined = np.concatenate((grouped, by_type), axis=-1)
    require(joined.shape == (16, 3, len(PRIMARY)), "wrong whole-article × fixed-fit primary matrix")
    article = joined.mean(axis=1)
    means = article.mean(axis=0)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = np.concatenate(tuple(indices[rng.integers(0, len(indices), size=(DRAW_COUNT, len(indices)))]
                                 for indices in bands), axis=1)
    deviations = article[draws].mean(axis=1)-means
    critical = float(np.quantile(np.abs(deviations).max(axis=1), .95))
    return {name: {**stats._point(joined[:, :, j], bands),
                   "simultaneous_paired_ci95": [float(means[j]-critical), float(means[j]+critical)]}
            for j, name in enumerate(PRIMARY)}


def reduce_complete(roster, fit_rows):
    registered = stats.checked_roster(roster)
    bands = tuple(np.flatnonzero(np.array(list(registered.values())) == i) for i in range(len(stats.WIDTHS)))
    admitted = stats.checked_fits(fit_rows)
    measured = [read_fit(admitted[seed], roster) for seed in stats.SEEDS]
    fixed, groups = (np.stack(values, axis=1) for values in zip(*measured, strict=True))
    ticks = np.array(TICKS[1:], dtype=np.float64)
    full = DENOMINATOR/(2.*ticks)
    f = ((fixed[..., 0]-fixed[..., 1])*full).mean(axis=4)
    g = ((groups[..., 0, :, :]-groups[..., 1, :, :])*full[:, None, None]).mean(axis=4)

    def scopes(groups, fixed):
        w, c = BANKS.index("W"), BANKS.index("C")
        return {"W": curve(groups[:, :, w], fixed[:, :, w], bands),
                "C": curve(groups[:, :, c], fixed[:, :, c], bands),
                "W_minus_C": curve(groups[:, :, w]-groups[:, :, c], fixed[:, :, w]-fixed[:, :, c], bands)}

    i, j = map(ARMS.index, ("oracle_full", "oracle_span"))
    gf, ff = (values[:, :, i]-values[:, :, j] for values in (g, f))
    w = gf[:, :, BANKS.index("W")]
    return {"study": STUDY, "articles_by_width": dict.fromkeys(stats.WIDTHS, 8), "fixed_fits": list(stats.SEEDS),
            "ticks": list(TICKS), "tick_denominator": DENOMINATOR, "target_decoder_layers_one_based": list(LAYERS),
            "layer_groups": list(GROUPS), "group_components": list(TERMS), "frozen_rays": list(ARMS),
            "by_arm": {arm: scopes(g[:, :, i], f[:, :, i]) for i, arm in enumerate(ARMS)},
            "full_minus_span": scopes(gf, ff), "W_full_minus_span_primary_bend": simultaneous(w[:, :, -1]-w[:, :, 0], bands),
            "units": "signed stock-scale gold projection change per supplied token per unit t",
            "bootstrap": {"draws": DRAW_COUNT, "seed": BOOTSTRAP_SEED, "family": list(PRIMARY),
                          "method": "paired stratified whole-article bootstrap with maximum absolute error"},
            "scoped_development_only": True, "individual_scores_exported": False, "held_role_opened": False,
            "gradient_recomputed": False, "fresh_role_authorized": False}


def aggregate_parity(result, prior):
    def flattened(obj):
        return (obj["mean"], *(obj["by_fit"][str(seed)] for seed in stats.SEEDS),
                *(obj["by_width"][width] for width in stats.WIDTHS))

    def match(scopes, old):
        for bank in (*BANKS, "W_minus_C"):
            for tick in map(str, TICKS[1:]):
                for new_name, old_name in (("secant", "by_component"), ("bend_from_1_over_256", "change_from_1_over_256")):
                    actual = flattened(scopes[bank][tick][new_name]["terminal_projection"])
                    archived = flattened(old[bank][tick][old_name]["fixed_stock_denominator"])
                    require(all(math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11) for a, b in zip(actual, archived, strict=True)),
                            "fresh residual telescope does not recover the earlier terminal cut aggregate")

    for arm in ARMS:
        match(result["by_arm"][arm], prior["by_arm"][arm])
    match(result["full_minus_span"], prior["full_minus_span"])
