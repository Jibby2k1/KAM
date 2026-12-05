"""Decompose the fixed Natural Questions removed-view intervention into two sign channels."""

import numpy as np

from grade_evidence_specific import BANDS, DRAWS, ROUTES, SEED, SEEDS, DIRECTIONS, bands_to_rows, require, scores


STUDY = "kam-nq-nuisance-weight-dose-signed-disturbance-v1"
PAIRED = ("odd_magnitude", "excess_even_magnitude", "disturbance")


def channels(plus, minus):
    even = (plus + minus) / 2.
    odd = (plus - minus) / 2.
    odd_magnitude, even_magnitude = abs(odd), abs(even)
    excess_even = np.maximum(even_magnitude - odd_magnitude, 0.)
    direct = (abs(plus) + abs(minus)) / 2.
    require(np.allclose(direct, odd_magnitude + excess_even, rtol=1e-13, atol=1e-13),
            "two-sign disturbance failed the exact scalar channel identity")
    return {
        "odd_magnitude": odd_magnitude,
        "even_magnitude": even_magnitude,
        "excess_even_magnitude": excess_even,
        "disturbance": direct,
        "strict_even_fraction": even_magnitude > odd_magnitude,
    }


def aggregate(stock, edited, untouched, kl, bands):
    strata = bands_to_rows(bands)
    stock, edited, _, _ = scores(stock, edited, untouched, kl)
    anchors = stock[..., 2, None]
    shifted = channels(edited[..., 0, 2] - anchors, edited[..., 1, 2] - anchors)
    comparisons = np.stack([shifted[metric][..., 2] - shifted[metric][..., 1]
                            for metric in PAIRED], axis=-1)
    by_article = comparisons.mean(axis=1)
    pooled = by_article.mean(axis=0)

    generator = np.random.Generator(np.random.PCG64(SEED))
    draw = np.concatenate([group[generator.integers(0, len(group), size=(DRAWS, len(group)))]
                           for group in strata], axis=1)
    centered = abs(by_article[draw].mean(axis=1) - pooled)
    half = float(np.quantile(centered.max(axis=(1, 2)), .95))
    contrasts = {}
    for index, route in enumerate(ROUTES):
        contrasts[route] = {}
        for channel_index, metric in enumerate(PAIRED):
            location = float(pooled[index, channel_index])
            effects = comparisons[:, :, index, channel_index]
            contrasts[route][metric] = {
                "sham_minus_protected": location,
                "simultaneous_paired_ci95": [location-half, location+half],
                "by_seed": {str(seed): float(effects[:, j].mean()) for j, seed in enumerate(SEEDS)},
                "by_width": {band: float(effects[group].mean()) for band, group in zip(BANDS, strata, strict=True)},
            }
    summaries = {route: {direction: {key: float(value[:, :, r, d].mean()) for key, value in shifted.items()}
                         for d, direction in enumerate(DIRECTIONS)}
                 for r, route in enumerate(ROUTES)}
    return {"study": STUDY, "articles": 24, "articles_by_width": dict.fromkeys(BANDS, 12),
            "by_route_and_direction": summaries, "contrasts": contrasts,
            "bootstrap": {"unit": "whole_article_balanced_by_width_with_fixed_seed_pairs",
                          "draws": DRAWS, "seed": SEED, "simultaneous_half_width": half,
                          "family": "six_nll_channel_effects"},
            "individual_records_exported": False, "independent_holdout_opened": False}
