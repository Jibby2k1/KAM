"""Reduce the complete, paired and sealed 16-article training trajectory."""

import numpy as np


FITS = (731201, 731211, 731221)
ROUTES = ("top4-odd", "top4-silu")
BASES = ("parent", "paired", "marginal", "shuffled")
AGES = (0, 4, 8, 16, 32)
VIEWS = ("I", "S", "R")
BANDS = ("2k-4k", "4k-8k")
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 20_000, 914057
MIN_EARLY_GAIN = 0.02
REMOVED_LIMIT, EQUIVALENCE = 0.01, 0.01
TERMINAL = ("evidence_gain", "increase_in_removal_sensitivity", "removed_loss_worsening")
CONTROLS = ("marginal", "shuffled")
SHAPE = (16, len(FITS), len(ROUTES), len(BASES), len(AGES), len(VIEWS))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def strata_for(bands):
    values = np.asarray(bands)
    require(values.shape == (16,), "complete development role required")
    groups = tuple(np.flatnonzero(values == band) for band in BANDS)
    require(tuple(map(len, groups)) == (8, 8), "development role needs both complete width strata")
    return groups


def extract(nll):
    require(nll.shape == SHAPE and np.isfinite(nll).all() and (nll >= 0.).all(),
            "a finite nonnegative native score is required in every cube cell")
    stock = nll[..., :1, :]
    require((stock == stock[:, :, :, :1]).all(), "registered stock age is not identical within each route")
    gain = stock - nll
    present = gain[..., :2].mean(axis=-1)
    early = present[..., [AGES.index(8), AGES.index(16)]].mean(axis=-1)
    late = (present[..., -1], gain[..., -1, 1] - gain[..., -1, 2], -gain[..., -1, 2])
    contrasts = {}
    for route_index, route in enumerate(ROUTES):
        for control in CONTROLS:
            selected, control_index = BASES.index("paired"), BASES.index(control)
            for name, cells in zip(("early", *TERMINAL), (early, *late), strict=True):
                contrasts[f"{route}.{control}.{name}"] = (cells[:, :, route_index, selected]
                                                          - cells[:, :, route_index, control_index])
    for control in CONTROLS:
        contrasts[f"interaction.{control}.early"] = (contrasts[f"top4-silu.{control}.early"]
                                                    - contrasts[f"top4-odd.{control}.early"])
    return present, contrasts


def simultaneous(contrasts, groups):
    names = tuple(contrasts)
    cube = np.stack([contrasts[name] for name in names], axis=2)
    article = cube.mean(axis=1)
    center = article.mean(axis=0)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    index = np.concatenate([group[rng.integers(len(group), size=(BOOTSTRAP_DRAWS, len(group)))] for group in groups],
                           axis=1)
    replicas = article[index].mean(axis=1)
    # All effects equal within every stratum have exactly zero conditional resampling variance.
    constant = np.logical_and.reduce([(np.ptp(article[group], axis=0) == 0) for group in groups])
    std = replicas.std(axis=0, ddof=1)
    std[constant] = 0.
    standardized = np.divide(replicas-center, std, out=np.zeros_like(replicas), where=std > 0.)
    critical = float(np.quantile(np.max(np.abs(standardized), axis=1), 0.95))
    rows = {}
    for i, name in enumerate(names):
        point = float(center[i])
        half = float(critical*std[i])
        rows[name] = {"mean": point, "paired_simultaneous_ci95": [point-half, point+half],
                      "by_fit": {str(seed): float(cube[:, j, i].mean()) for j, seed in enumerate(FITS)},
                      "by_width": {band: float(article[group, i].mean()) for band, group in zip(BANDS, groups, strict=True)}}
    return rows, critical


def decisions(results):
    routes = {}
    for route in ROUTES:
        control_checks = {}
        for control in CONTROLS:
            def row(contrast):
                return results[f"{route}.{control}.{contrast}"]

            early = row("early")
            control_checks[control] = {
                "early_material_all_fits": (early["mean"] >= MIN_EARLY_GAIN and early["paired_simultaneous_ci95"][0] > 0.
                                            and all(value > 0. for value in early["by_fit"].values())),
                "terminal_evidence_gain": row("evidence_gain")["paired_simultaneous_ci95"][0] > 0.,
                "removal_sensitivity_increases": row("increase_in_removal_sensitivity")["paired_simultaneous_ci95"][0] > 0.,
                "removed_loss_preserved": row("removed_loss_worsening")["paired_simultaneous_ci95"][1] < REMOVED_LIMIT,
            }
        routes[route] = {"checks": control_checks,
                         "passes_development_gate": all(all(check.values()) for check in control_checks.values())}
    nonlinear = results["interaction.marginal.early"]
    lower, upper = nonlinear["paired_simultaneous_ci95"]
    return {"routes": routes,
            "positive_silu_interaction": nonlinear["mean"] >= MIN_EARLY_GAIN and lower > 0.,
            "silu_interaction_inside_equivalence_band": lower >= -EQUIVALENCE and upper <= EQUIVALENCE,
            "independent_confirmation_authorized": False}


def grade(nll, bands):
    groups = strata_for(bands)
    nll = np.asarray(nll, dtype=np.float64)
    present, contrasts = extract(nll)
    paired, critical = simultaneous(contrasts, groups)
    return {"study": "kam-nq-matched-native-development-v1", "articles_by_width": dict.fromkeys(BANDS, 8),
            "fixed_seeds": list(FITS), "routes": list(ROUTES), "candidate_bases": list(BASES),
            "exposures": list(AGES), "input_views": list(VIEWS),
            "native_nll_route_basis_age_view": nll.mean(axis=(0, 1)).tolist(),
            "evidence_present_gain_route_basis_age": present.mean(axis=(0, 1)).tolist(),
            "paired_effects": paired, "decision": decisions(paired),
            "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "whole_article_with_fixed_fits",
                          "interval": "centered_standardized_maximum", "simultaneous_critical": critical},
            "individual_scores_exported": False, "independent_holdout_opened": False}
