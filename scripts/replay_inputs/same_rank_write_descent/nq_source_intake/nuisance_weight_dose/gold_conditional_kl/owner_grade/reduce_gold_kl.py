"""Fixed paired analysis of the gold-event and remaining-vocabulary KL split."""

import numpy as np


STUDY = "kam-nq-weight-dose-gold-other-kl-decomposition-v1"
SEEDS = (731201, 731211, 731221)
ROUTES = ("top4-odd", "top4-silu")
DIRECTIONS = ("full", "protected", "sham")
SIGNS = ("plus", "minus")
BANDS = ("2k-4k", "4k-8k")
COMPONENTS = ("total_kl", "gold_event_kl", "weighted_other_kl", "conditional_other_kl")
EFFECTS = (*COMPONENTS[:3], "weighted_other_minus_gold_excess")
DRAWS, BOOTSTRAP_SEED = 20_000, 914071
ABSOLUTE, RELATIVE = 1e-12, 1e-10
PRIMARY = tuple(f"{route}.{term}" for route in ROUTES for term in EFFECTS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tolerance(first, second):
    return ABSOLUTE+RELATIVE*np.maximum(np.abs(first), np.abs(second))


def concentration(intervals):
    total, gold, other, dominance = (intervals[term]["simultaneous_paired_ci95"] for term in EFFECTS)
    if total[0] > 0 and other[0] > 0 and dominance[0] > 0:
        return "weighted_other_contribution"
    if total[0] > 0 and gold[0] > 0 and dominance[1] < 0:
        return "gold_event_contribution"
    return "unresolved"


def bands(ordered):
    membership = np.array(ordered)
    strata = tuple(np.flatnonzero(membership == width) for width in BANDS)
    require(membership.shape == (24,) and tuple(len(indices) for indices in strata) == (12, 12),
            "both complete fixed NQ width bands are required")
    return strata


def paired_intervals(signed, strata):
    # Native components have already averaged their answer tokens within each article and sign.
    per_article = signed.mean(axis=(1, 3))
    mean = per_article.mean(axis=0)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = np.concatenate([group[rng.integers(len(group), size=(DRAWS, len(group)))] for group in strata], axis=1)
    differences = np.abs(per_article[draws].mean(axis=1)-mean)
    half = float(np.quantile(differences.max(axis=(1, 2)), .95, method="linear"))
    by_seed = signed.mean(axis=(0, 3))
    by_sign = signed.mean(axis=(0, 1))
    by_width = [per_article[group].mean(axis=0) for group in strata]
    results = {}
    for route_index, route in enumerate(ROUTES):
        entries = {}
        for i, term in enumerate(EFFECTS):
            value = float(mean[route_index, i])
            entries[term] = {"mean": value, "simultaneous_paired_ci95": [value-half, value+half],
                             "by_seed": {str(seed): float(by_seed[j, route_index, i]) for j, seed in enumerate(SEEDS)},
                             "by_sign": {sign: float(by_sign[route_index, j, i]) for j, sign in enumerate(SIGNS)},
                             "by_width": {width: float(by_width[j][route_index, i]) for j, width in enumerate(BANDS)}}
        results[route] = entries
    return results, half


def grade(values, stock_other_mass, width_bands):
    value = np.asarray(values, dtype=np.float64)
    mass = np.asarray(stock_other_mass, dtype=np.float64)
    strata = bands(width_bands)
    require(value.shape == (24, 3, 2, 3, 2, 4) and mass.shape == (24, 3, 2)
            and np.isfinite(value).all() and np.isfinite(mass).all()
            and (value >= 0.).all() and ((mass >= 0.) & (mass <= 1.)).all(), "the complete finite KL component or stock mass array changed")
    total, gold, weighted, conditional = np.moveaxis(value, -1, 0)
    require((np.abs(total-gold-weighted) <= tolerance(total, gold+weighted)).all()
            and (weighted <= conditional+tolerance(weighted, conditional)).all(), "native KL components do not close")
    difference = value[:, :, :, 1, :, :3]-value[:, :, :, 2, :, :3]
    signed = np.concatenate([difference, (difference[..., 2]-difference[..., 1])[..., None]], axis=-1)
    primary, half = paired_intervals(signed, strata)
    pooled = value.mean(axis=(0, 1))
    mass_by_seed = mass.mean(axis=0)
    descriptions = {}
    for i, route in enumerate(ROUTES):
        descriptions[route] = {
            "stock_other_probability": {
                "mean": float(mass[:, :, i].mean()),
                "by_seed": {str(seed): float(mass_by_seed[j, i]) for j, seed in enumerate(SEEDS)},
                "by_width": {width: float(mass[strata[j], :, i].mean()) for j, width in enumerate(BANDS)},
            },
            "directions": {direction: {sign: {component: float(pooled[i, j, k, m]) for m, component in enumerate(COMPONENTS)}
                                       for k, sign in enumerate(SIGNS)} for j, direction in enumerate(DIRECTIONS)},
        }
    return {"study": STUDY, "articles": 24, "articles_by_width": dict.fromkeys(BANDS, 12), "archived_seeds": list(SEEDS),
            "routes": list(ROUTES), "directions": list(DIRECTIONS), "signs": list(SIGNS),
            "contrasts_protected_minus_sham": primary, "descriptive_by_route": descriptions,
            "decision": {route: concentration(summary) for route, summary in primary.items()},
            "bootstrap": {"draws": DRAWS, "seed": BOOTSTRAP_SEED, "family": list(PRIMARY),
                          "simultaneous_half_width": half, "unit": "whole_article_within_width_and_fixed_paired_seeds"},
            "original_reserved_holdout_opened": False, "individual_records_exported": False}
