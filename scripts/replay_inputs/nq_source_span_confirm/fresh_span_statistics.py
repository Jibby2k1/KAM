"""Paired stratified Natural Questions inference for 12 fixed model states."""

import numpy as np

import run_fresh_span as design


DRAWS, SEED = 20_000, 901261
STOCK_TARGET, WITNESS_TARGET, ARCH_TARGET = .10, .10, .05
PRIMARY = ("silu_256_W", "silu_256_specificity", "late_silu_minus_linear_specificity", "specificity_learning_interaction")
ENDPOINTS = ("acquisition", "loss", "signed_transport", "drift")


def contrasts(stock, edited):
    stock = np.asarray(stock, dtype=np.float64)
    edited = np.asarray(edited, dtype=np.float64)
    repeats = (len(design.SEEDS), len(design.ARMS), len(design.AGES))
    require = design.require
    require(stock.shape == (2 * design.ROLE_COUNTS["confirmation"], *repeats, len(design.HOSTS))
            and edited.shape == (len(stock), *repeats, len(design.CUTS), len(design.HOSTS), len(design.SETS))
            and all(np.isfinite(array).all() and (array <= 0.).all() for array in (stock, edited)),
            "fixed source/fits/arms/ages/cuts/hosts score grid differs")
    acquisition = edited[..., 0, :] - stock[..., 0, None, None]
    loss = stock[..., 1, None, None] - edited[..., 1, :]
    signed_transport = (acquisition + loss) / 2.
    return {"stock": stock[..., 1] - stock[..., 0], "stock_levels": stock, "edited_levels": edited,
            "acquisition": acquisition, "loss": loss, "signed_transport": signed_transport,
            "drift": (acquisition - loss) / 2.,
            "specificity": signed_transport[..., 0] - signed_transport[..., 1],
            "nonadditivity": signed_transport[..., 2] - signed_transport[..., 0] - signed_transport[..., 1]}


def article_draws():
    """Each replicate resamples 48 rows per band, lower first in the pinned RNG."""
    count = design.ROLE_COUNTS["confirmation"]
    rng = np.random.Generator(np.random.PCG64(SEED))
    return np.concatenate([rng.integers(start, start + count, (DRAWS, count), dtype=np.int64)
                           for start in (0, count)], axis=1)


def paired_summaries(columns, draws):
    names = tuple(columns)
    values = np.stack(tuple(columns.values()), axis=-1)
    design.require(values.shape == (draws.shape[1], len(design.SEEDS), len(names)) and np.isfinite(values).all(),
                   "paired article/fixed-fit matrix differs")
    paired = values.mean(axis=1)
    center = paired.mean(axis=0)
    samples = np.concatenate([paired[:, start:start + 6][draws].mean(axis=1)
                              for start in range(0, len(names), 6)], axis=1)
    intervals = np.quantile(samples, [.025, .975], axis=0).T
    points = values.mean(axis=0)
    estimates = {name: {"mean": float(center[i]), "pointwise_ci95": intervals[i].tolist(),
                        "by_fit": dict(zip(map(str, design.SEEDS), points[:, i].tolist(), strict=True))}
                 for i, name in enumerate(names)}
    return estimates, samples


def primary_data(data):
    c = design.CUTS.index("post_block16")
    l, s = (design.ARMS.index(arm) for arm in ("top4-linear", "top4-silu"))
    early, late = (design.AGES.index(age) for age in (64, 256))
    specificity = data["specificity"][..., c]
    silu_256 = specificity[:, :, s, late]
    silu_64 = specificity[:, :, s, early]
    linear_256 = specificity[:, :, l, late]
    linear_64 = specificity[:, :, l, early]
    return dict(zip(PRIMARY, (data["signed_transport"][:, :, s, late, c, 0], silu_256, silu_256 - linear_256,
                             (silu_256 - silu_64) - (linear_256 - linear_64)), strict=True))


def simultaneous(data, draws):
    estimates, samples = paired_summaries(primary_data(data), draws)
    center = np.asarray([estimates[key]["mean"] for key in PRIMARY])
    radius = float(np.quantile(np.max(np.abs(samples - center), axis=1), .95))
    return {"family": list(PRIMARY), "method": "unstudentized_max_abs_centered_stratified_whole_article_bootstrap",
            "simultaneous_radius": radius, "estimates": {
                key: {**estimates[key], "simultaneous_ci95": [float(center[i] - radius), float(center[i] + radius)]}
                for i, key in enumerate(PRIMARY)}}


def describe(data, draws):
    cols = {}
    for a, arm in enumerate(design.ARMS):
        for t, age in enumerate(design.AGES):
            key = (arm, str(age))
            cols[(*key, "stock")] = data["stock"][:, :, a, t]
            for h, host in enumerate(design.HOSTS):
                cols[(*key, "stock", host)] = data["stock_levels"][:, :, a, t, h]
            for c, cut in enumerate(design.CUTS):
                for name in ("specificity", "nonadditivity"):
                    cols[(*key, cut, name)] = data[name][:, :, a, t, c]
                for g, group in enumerate(design.SETS):
                    for name in ENDPOINTS:
                        cols[(*key, cut, group, name)] = data[name][:, :, a, t, c, g]
    values, _ = paired_summaries(cols, draws)

    def state(arm, age):
        key = arm, str(age)
        return {"stock_sham_minus_removed": values[(*key, "stock")],
                "stock_likelihood": {host: values[(*key, "stock", host)] for host in design.HOSTS},
                "cuts": {cut: {**{name: values[(*key, cut, name)] for name in ("specificity", "nonadditivity")},
                               "groups": {group: {name: values[(*key, cut, group, name)] for name in ENDPOINTS}
                                          for group in design.SETS}} for cut in design.CUTS}}

    return {arm: {str(age): state(arm, age) for age in design.AGES} for arm in design.ARMS}


def decide(stock, primary):
    values = primary["estimates"]
    stock_ok = stock["mean"] >= STOCK_TARGET and stock["pointwise_ci95"][0] > 0. and all(
        point > 0. for point in stock["by_fit"].values())

    def robust(item):
        return item["simultaneous_ci95"][0] > 0. and all(point > 0. for point in item["by_fit"].values())

    witness = values[PRIMARY[0]]
    replicated = stock_ok and witness["mean"] >= WITNESS_TARGET and robust(witness) and robust(values[PRIMARY[1]])
    contrasts = {}
    for label in PRIMARY[2:]:
        item = values[label]
        lower, upper = item["simultaneous_ci95"]
        gain = replicated and item["mean"] >= ARCH_TARGET and robust(item)
        equivalent = -ARCH_TARGET < lower <= upper < ARCH_TARGET
        excluded = upper < ARCH_TARGET
        contrasts[label] = {"gain_supported": gain, "practically_equivalent": equivalent,
                            "positive_threshold_excluded": excluded, "positive_in_all_three_fits": all(
                                point > 0. for point in item["by_fit"].values()),
                            "classification": "gain_supported" if gain else "practically_equivalent" if equivalent
                            else "positive_threshold_excluded" if excluded else "inconclusive"}
    return {"focal_stock_gate_passed": stock_ok, "focal_stock_target": STOCK_TARGET,
            "witness_target": WITNESS_TARGET, "witness_mean_at_or_above_target": witness["mean"] >= WITNESS_TARGET,
            "focal_witness_robust_positive": robust(witness), "focal_specificity_robust_positive": robust(values[PRIMARY[1]]),
            "source_transport_replicated": replicated, "architecture_threshold_and_equivalence_halfwidth": ARCH_TARGET,
            "architecture_contrasts": contrasts}


def analyze(stock, edited):
    data = contrasts(stock, edited)
    draws = article_draws()
    primary = simultaneous(data, draws)
    states = describe(data, draws)
    focal_stock = states["top4-silu"]["256"]["stock_sham_minus_removed"]
    return {"bootstrap": {"draws": DRAWS, "seed": SEED, "generator": "PCG64", "unit": "whole_article",
                          "width_bands_in_rng_order": list(design.BANDS),
                          "draws_per_band_within_replicate": design.ROLE_COUNTS["confirmation"],
                          "average_fixed_fits_within_article": True},
            "units": "teacher_forced_nats_per_answer_token", "states": states, "primary": primary,
            "decision": decide(focal_stock, primary)}
