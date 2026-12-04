"""Paired safe statistics for a fixed untouched-recipient development panel."""

from hashlib import sha256
import json
import math
import re

import numpy as np


STUDY = "kam-nq-untouched-recipient-age-development-statistics-v1"
SEEDS = (731201, 731211, 731221)
MAPS = ("top4-linear", "top4-silu")
AGES = ("64", "256")
DOSES = ("low", "high")
BASE = ("full", "high")
BANKS = ("W", "C")
HOSTS = ("removed", "sham")
WIDTHS = ("2k-4k", "4k-8k")
MEASURES = ("witness_transport", "editorial_transport", "specificity")
PRIMARY = ("angle", "norm", "angle_minus_norm", "late_high")
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 20_000, 271033
PRACTICAL, EQUIVALENCE = .05, .05
BASE_TARGETS = {"full": .10, "high": .01}
HEX = re.compile(r"[0-9a-f]{64}\Z")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def exact_keys(value, names):
    return type(value) is dict and set(value) == set(names)


def commitment(value):
    stable = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(stable).hexdigest()


def exact_fp64(first, second):
    return first.shape == second.shape and first.dtype == second.dtype == np.float64 and np.array_equal(
        first.view(np.uint64), second.view(np.uint64)
    )


def checked_roster(roster):
    require(type(roster) is list and 12 <= len(roster) <= 16, "the admitted engineering roster must contain 12–16 sources")
    ids, bands = [], []
    for item in roster:
        require(exact_keys(item, ("id", "width")) and type(item["id"]) is str and HEX.fullmatch(item["id"])
                and type(item["width"]) is int and 2048 < item["width"] <= 8192,
                "the admitted article identity or width is malformed")
        ids.append(item["id"])
        bands.append(0 if item["width"] <= 4096 else 1)
    require(len(set(ids)) == len(ids), "the admitted engineering roster contains a repeated article")
    indices = [np.flatnonzero(np.array(bands) == i) for i in range(len(WIDTHS))]
    require(all(len(positions) >= 6 for positions in indices), "each locked width band requires at least six articles")
    return ids, indices


def finite_means(value):
    require(exact_keys(value, HOSTS), "the paired recipient host-score envelope differs")
    means = [value[host] for host in HOSTS]
    require(all(type(item) in (float, int) and math.isfinite(item) and item <= 0. for item in means),
            "expected finite nonpositive mean answer log likelihoods")
    return means


def bank_scores(cell):
    require(exact_keys(cell, BANKS), "witness and editorial scores are both required")
    return [finite_means(cell[bank]) for bank in BANKS]


def load(scores_by_fit, roster):
    ids, bands = checked_roster(roster)
    string_seeds = tuple(map(str, SEEDS))
    if exact_keys(scores_by_fit, string_seeds):
        scores_by_fit = {seed: scores_by_fit[str(seed)] for seed in SEEDS}
    require(exact_keys(scores_by_fit, SEEDS), "expected exact original fixed fit IDs")
    arms = np.empty((len(ids), len(SEEDS), len(MAPS), len(AGES), len(DOSES), len(BANKS), len(HOSTS)), dtype=np.float64)
    stock = np.empty((len(ids), len(SEEDS), len(HOSTS)), dtype=np.float64)
    base = np.empty((len(ids), len(SEEDS), len(BASE), len(BANKS), len(HOSTS)), dtype=np.float64)
    receipts = {}
    for f, seed in enumerate(SEEDS):
        rows = scores_by_fit[seed]
        require(type(rows) is list and len(rows) == len(ids), "an admitted article is missing from a fit tape")
        for i, (row, article) in enumerate(zip(rows, ids, strict=True)):
            require(exact_keys(row, ("id", "stock", "arms", "base")) and row["id"] == article
                    and exact_keys(row["arms"], MAPS) and exact_keys(row["base"], BASE),
                    "the score tape lost its exact admitted article, map or residual baseline roster")
            stock[i, f] = finite_means(row["stock"])
            for k, key in enumerate(BASE):
                base[i, f, k] = bank_scores(row["base"][key])
            for m, donor in enumerate(MAPS):
                by_age = row["arms"][donor]
                require(exact_keys(by_age, AGES), "both fixed donor ages are required")
                for a, age in enumerate(AGES):
                    by_dose = by_age[age]
                    require(exact_keys(by_dose, DOSES), "both common intervention doses are required")
                    for d, dose in enumerate(DOSES):
                        arms[i, f, m, a, d] = bank_scores(by_dose[dose])
        receipts[str(seed)] = commitment(rows)
    for f in range(1, len(SEEDS)):
        require(exact_fp64(stock[:, 0], stock[:, f]) and exact_fp64(base[:, 0, 0], base[:, f, 0]),
                "untouched native stock or full residual scores failed exact across-fit replay")
    return stock, arms, base, bands, receipts


def reduce_bank(host_deltas):
    removed, sham = host_deltas[..., 0], host_deltas[..., 1]
    transport = (removed - sham) / 2.
    witness, editorial = transport[..., 0], transport[..., 1]
    return np.stack((witness, editorial, witness - editorial), axis=-1)


def factorial(table):
    """Return matched age and dose changes for all transport measures."""
    early_l, early_h, late_l, late_h = (table[:, :, :, a, d, :] for a, d in ((0, 0), (0, 1), (1, 0), (1, 1)))
    angle_l, angle_h = late_l - early_l, late_h - early_h
    norm_e, norm_l = early_h - early_l, late_h - late_l
    angle = .5 * (angle_l + angle_h)
    norm = .5 * (norm_e + norm_l)
    difference = angle - norm
    interaction = angle_h - angle_l
    require(np.allclose(difference, late_l - early_h, rtol=1e-12, atol=1e-13)
            and np.allclose(angle + norm, late_h - early_l, rtol=1e-12, atol=1e-13)
            and np.allclose(interaction, norm_l - norm_e, rtol=1e-12, atol=1e-13),
            "the paired factorial calculation failed algebraic closure")
    return {"angle": angle, "norm": norm, "angle_minus_norm": difference, "late_high": late_h,
            "age_change_at_low": angle_l, "age_change_at_high": angle_h,
            "dose_change_at_64": norm_e, "dose_change_at_256": norm_l, "interaction": interaction}


def draws_by_width(bands, draws=BOOTSTRAP_DRAWS):
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    return tuple(rng.integers(0, len(indices), size=(draws, len(indices))) for indices in bands)


def strengths(values, bands, maps=None):
    columns = np.stack([values[index].mean(axis=0) for index in bands])
    by_width = columns.mean(axis=(1, 2))
    by_fit = columns.mean(axis=(0, 2))
    report = {
        "mean": float(columns.mean()),
        "by_fit": dict(zip(map(str, SEEDS), by_fit.tolist(), strict=True)),
        "by_width": dict(zip(WIDTHS, by_width.tolist(), strict=True)),
        "by_fit_width": {str(seed): dict(zip(WIDTHS, columns[:, i, :].mean(axis=-1).tolist(), strict=True))
                         for i, seed in enumerate(SEEDS)},
    }
    if maps is not None:
        by_map = columns.mean(axis=(0, 1))
        report["by_map"] = dict(zip(maps, by_map.tolist(), strict=True))
        report["by_map_width"] = {
            donor: dict(zip(WIDTHS, columns[:, :, m].mean(axis=1).tolist(), strict=True))
            for m, donor in enumerate(maps)
        }
        report["by_fit_map"] = {
            str(seed): dict(zip(maps, columns[:, i, :].mean(axis=0).tolist(), strict=True))
            for i, seed in enumerate(SEEDS)
        }
    return report


def samples(values, bands, draws):
    # A common whole-article index is used for every recipient, fit, arm and cell.
    collapsed = values.mean(axis=(1, 2))
    return .5 * sum(collapsed[index][sample].mean(axis=1) for index, sample in zip(bands, draws, strict=True))


def pointwise(values, bands, draws, maps=None):
    return {**strengths(values, bands, maps), "paired_pointwise_ci95": np.quantile(
        samples(values, bands, draws), [.025, .975], method="linear").tolist()}


def all_measures(data, bands, draws, maps=None):
    return {name: pointwise(data[..., i], bands, draws, maps) for i, name in enumerate(MEASURES)}


def simultaneous(values, bands, draws):
    ordered = {name: values[name][..., 2] for name in PRIMARY}
    points = {name: strengths(value, bands, MAPS) for name, value in ordered.items()}
    fluctuation = np.stack([samples(value, bands, draws) - points[name]["mean"]
                            for name, value in ordered.items()], axis=1)
    radius = float(np.quantile(np.max(np.abs(fluctuation), axis=1), .95, method="linear"))
    return {name: {**summary, "paired_simultaneous_ci95": [summary["mean"] - radius, summary["mean"] + radius]}
            for name, summary in points.items()}, radius


def inside(bounds):
    return -EQUIVALENCE < bounds[0] <= bounds[1] < EQUIVALENCE


def material(estimate, sign=1.):
    lower, upper = estimate["paired_simultaneous_ci95"]
    return bool(sign * estimate["mean"] >= PRACTICAL and (lower > 0. if sign == 1. else upper < 0.)
                and all(sign * value > 0. for value in estimate["by_fit"].values())
                and all(sign * value > 0. for value in estimate["by_map"].values()))


def classify(inference, residual):
    residual_decisions = {}
    for key, target in BASE_TARGETS.items():
        baseline = residual[key]["specificity"]
        residual_decisions[key] = {"point_floor_at_least": target,
                                   "passed": bool(baseline["mean"] >= target and baseline["paired_pointwise_ci95"][0] > 0.)}
    controls_pass = all(item["passed"] for item in residual_decisions.values())
    late_positive = inference["late_high"]["mean"] > 0.
    angle, norm = (material(inference[name]) and late_positive for name in ("angle", "norm"))
    angle_over_norm = angle and material(inference["angle_minus_norm"])
    norm_over_angle = norm and material(inference["angle_minus_norm"], -1.)
    equivalent = {name: inside(item["paired_simultaneous_ci95"]) if controls_pass else None
                  for name, item in inference.items()}
    positive_u = angle or norm
    if controls_pass:
        outcome = "residual_controls_qualified"
    elif positive_u:
        outcome = "positive_u_without_matched_x_calibration"
    else:
        outcome = "inconclusive_without_residual_controls"
    return {
        "residual_controls": residual_decisions,
        "joint_residual_controls_passed": controls_pass,
        "late_high_positive": late_positive,
        "late_high_simultaneous_lower_positive": inference["late_high"]["paired_simultaneous_ci95"][0] > 0.,
        "raw_u_positive_screen": {"angle": angle, "norm": norm, "angle_over_norm": angle_over_norm,
                                  "norm_over_angle": norm_over_angle},
        "comparable_scale_positive_screen": {"angle": controls_pass and angle, "norm": controls_pass and norm,
                                              "angle_over_norm": controls_pass and angle_over_norm,
                                              "norm_over_angle": controls_pass and norm_over_angle},
        "equivalence_eligible": controls_pass,
        "practical_equivalence_within_plus_minus_0p05": equivalent,
        "interpretation": outcome,
    }


def summarize(scores_by_fit, roster):
    """Reduce private aligned means to safe fixed-fit/width/map aggregates and commitments."""
    stock, arms, base, bands, pins = load(scores_by_fit, roster)
    treatments = reduce_bank(arms - stock[:, :, None, None, None, None, :])
    controls = reduce_bank(base - stock[:, :, None, None, :])[:, :, None]
    measured = factorial(treatments)
    draws = draws_by_width(bands)
    primary, radius = simultaneous(measured, bands, draws)
    residual = {name: all_measures(controls[:, :, :, k], bands, draws) for k, name in enumerate(BASE)}
    results = {
        "study": STUDY, "scope": "untouched_recipient_fixed_engineering_articles",
        "units": "teacher_forced_nats_per_answer_token", "article_count": len(roster),
        "articles_by_width": {name: len(index) for name, index in zip(WIDTHS, bands, strict=True)},
        "fixed_fit_seeds": list(SEEDS), "donor_maps": list(MAPS),
        "canonical_roster_sha256": commitment(roster), "canonical_score_rows_sha256_by_fit": pins,
        "stock_and_full_residual_bitwise_repeat_across_fits": True,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "generator": "PCG64",
                      "unit": "paired_whole_article_within_width", "width_weights": dict.fromkeys(WIDTHS, .5),
                      "fixed_fit_weights": dict.fromkeys(map(str, SEEDS), 1. / len(SEEDS)),
                      "map_weights": dict.fromkeys(MAPS, 1. / len(MAPS)),
                      "simultaneous_method": "95th_percentile_of_maximum_absolute_centered_error",
                      "pointwise_method": "two_sided_percentile", "interpolation": "linear",
                      "family": list(PRIMARY), "simultaneous_radius": radius},
        "primary": primary, "residual_baselines_pointwise": residual,
        "factorial_measures_pointwise": {name: all_measures(values, bands, draws, MAPS)
                                        for name, values in measured.items()},
        "age_dose_pointwise": {age: {dose: all_measures(treatments[:, :, :, a, d], bands, draws, MAPS)
                                     for d, dose in enumerate(DOSES)} for a, age in enumerate(AGES)},
        "decision": classify(primary, residual),
        "individual_outcomes_exported": False,
    }
    return results
