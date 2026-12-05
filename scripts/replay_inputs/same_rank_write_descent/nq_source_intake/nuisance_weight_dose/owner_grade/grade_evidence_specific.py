"""Grade the preregistered finite, matched weight intervention on all fresh articles."""

import numpy as np


STUDY = "kam-nq-evidence-specific-finite-evaluation-v1"
SEEDS = (731201, 731211, 731221)
ROUTES = ("top4-odd", "top4-silu")
DIRECTIONS = ("full", "protected", "sham")
SIGNS = ("plus", "minus")
VIEWS = ("I", "S", "R")
BANDS = ("2k-4k", "4k-8k")
DRAWS = 20_000
SEED = 914071
METRICS = ("protected_evidence_present_gain", "protected_minus_sham_evidence_present_gain",
           "sham_minus_protected_removed_disturbance", "protected_minus_sham_removal_sensitivity")
GEOMETRY = (24, len(SEEDS), len(ROUTES))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bands_to_rows(bands):
    values = np.asarray(bands)
    require(values.shape == (24,), "only the whole enrolled source role can be graded")
    indices = tuple(np.flatnonzero(values == band) for band in BANDS)
    require(tuple(len(index) for index in indices) == (12, 12),
            "the fixed source role must contain exactly twelve articles per width band")
    return indices


def scores(stock, edited, untouched, removed_kl):
    inputs = [np.asarray(value, dtype=np.float64) for value in (stock, edited, untouched, removed_kl)]
    expected = ((*GEOMETRY, len(VIEWS)), (*GEOMETRY, len(DIRECTIONS), len(SIGNS), len(VIEWS)),
                (GEOMETRY[0], len(VIEWS)), (*GEOMETRY, len(DIRECTIONS), len(SIGNS)))
    require(tuple(value.shape for value in inputs) == expected and all(np.isfinite(value).all() for value in inputs)
            and all((value >= 0).all() for value in inputs[:3]) and (inputs[3] >= -1e-9).all(),
            "every registered native scalar must be complete and finite")
    return inputs


def measures(stock, edited):
    plus, minus = edited[..., 0, :], edited[..., 1, :]
    signed = (minus - plus) / 2.
    present = (signed[..., 0] + signed[..., 1]) / 2.
    sensitivity = signed[..., 1] - signed[..., 2]
    stock_removed = stock[..., 2, None]
    disturbance = (abs(plus[..., 2] - stock_removed) + abs(minus[..., 2] - stock_removed)) / 2.
    _, protected, sham = range(len(DIRECTIONS))
    output = {}
    for i, route in enumerate(ROUTES):
        output[f"{route}.{METRICS[0]}"] = present[:, :, i, protected]
        output[f"{route}.{METRICS[1]}"] = present[:, :, i, protected] - present[:, :, i, sham]
        output[f"{route}.{METRICS[2]}"] = disturbance[:, :, i, sham] - disturbance[:, :, i, protected]
        output[f"{route}.{METRICS[3]}"] = sensitivity[:, :, i, protected] - sensitivity[:, :, i, sham]
    effect = METRICS[3]
    output["silu_minus_odd.interaction_removal_sensitivity"] = (
        output[f"top4-silu.{effect}"] - output[f"top4-odd.{effect}"])
    return signed, present, sensitivity, disturbance, output


def paired_intervals(effects, strata):
    names = tuple(effects)
    dense = np.stack([effects[name] for name in names], axis=-1)
    require(dense.shape == (24, len(SEEDS), 2 * len(METRICS) + 1), "wrong complete paired effect family")
    per_article = dense.mean(axis=1)
    center = per_article.mean(axis=0)
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = np.concatenate([group[rng.integers(0, len(group), size=(DRAWS, len(group)))]
                            for group in strata], axis=1)
    deviations = np.abs(per_article[draws].mean(axis=1) - center)
    half = float(np.quantile(deviations.max(axis=1), .95))
    reported = {}
    for i, name in enumerate(names):
        reported[name] = {
            "mean": float(center[i]),
            "simultaneous_paired_ci95": [float(center[i]-half), float(center[i]+half)],
            "by_seed": {str(seed): float(dense[:, j, i].mean()) for j, seed in enumerate(SEEDS)},
            "by_width": {band: float(per_article[group, i].mean())
                         for band, group in zip(BANDS, strata, strict=True)},
        }
    return reported, half


def decisions(results):
    output = {}
    for route in ROUTES:
        present, noninferiority, disturbance, sensitivity = (results[f"{route}.{name}"] for name in METRICS)
        gates = {
            "protected_evidence_present_gain_positive": present["simultaneous_paired_ci95"][0] > 0.,
            "protected_evidence_present_gain_preserved_vs_sham": noninferiority["simultaneous_paired_ci95"][0] > -.01,
            "protected_removed_disturbance_reduced": (disturbance["mean"] >= .01
                                                     and disturbance["simultaneous_paired_ci95"][0] > 0.),
            "protected_removal_sensitivity_improves_in_all_seeds": (
                sensitivity["mean"] >= .02 and sensitivity["simultaneous_paired_ci95"][0] > 0.
                and all(gain > 0. for gain in sensitivity["by_seed"].values())),
        }
        output[route] = {"conditions": gates, "passes_registered_route_test": all(gates.values())}
    return {"by_route": output, "independent_confirmation_authorized": False}


def grade(stock, edited, untouched, removed_kl, bands):
    strata = bands_to_rows(bands)
    stock, edited, untouched, kl = scores(stock, edited, untouched, removed_kl)
    signed, present, sensitivity, disturbance, effects = measures(stock, edited)
    contrasts, half = paired_intervals(effects, strata)
    return {"study": STUDY, "articles_by_width": dict.fromkeys(BANDS, 12), "archived_seeds": list(SEEDS),
            "routes": list(ROUTES), "directions": list(DIRECTIONS), "signs": list(SIGNS), "input_views": list(VIEWS),
            "native_nll_stock_route_view": stock.mean(axis=(0, 1)).tolist(),
            "untouched_nll_by_view": untouched.mean(axis=0).tolist(),
            "native_nll_route_direction_sign_view": edited.mean(axis=(0, 1)).tolist(),
            "native_removed_kl_route_direction_sign": kl.mean(axis=(0, 1)).tolist(),
            "native_signed_gain_route_direction_view": signed.mean(axis=(0, 1)).tolist(),
            "evidence_present_gain_route_direction": present.mean(axis=(0, 1)).tolist(),
            "removal_sensitivity_route_direction": sensitivity.mean(axis=(0, 1)).tolist(),
            "removed_disturbance_route_direction": disturbance.mean(axis=(0, 1)).tolist(),
            "paired_primary_effects": contrasts,
            "bootstrap": {"unit": "whole_article_balanced_by_width_with_fixed_seed_pairs",
                          "draws": DRAWS, "seed": SEED,
                          "simultaneous_interval": "max_absolute_centered_error_over_all_nine_effects",
                          "simultaneous_half_width": half},
            "decision": decisions(contrasts), "individual_scores_exported": False,
            "independent_holdout_opened": False}
