"""Outcome-sealed Natural Questions signed-transport reduction, NumPy only."""

from hashlib import sha256
import json
import math
import re
import struct

import numpy as np


STUDY = "kam-nq-frozen-suffix-reader-metric-development-v1"
SEEDS = (731201, 731211, 731221)
DOSES = ("high", "low")
BANKS = ("W", "C")
HOSTS = ("removed", "sham")
SIGNS = ("plus", "minus")
DIRECTIONS = ("X", "U", "B")
WIDTHS = ("2k-4k", "4k-8k")
PARTS = ("odd", "even")
PATHS = ("native", "shadow", "predicted")
REMAINDERS = {"shadow_minus_predicted": ("shadow", "predicted"), "native_minus_shadow": ("native", "shadow"),
              "native_minus_predicted": ("native", "predicted")}
PRIMARY = ("native", "predicted", "native_minus_predicted", "squared_error_improvement_over_zero",
           "shadow_minus_predicted", "native_minus_shadow")
GEOMETRY = ("gradient_rms_dual", "signed_gradient_cosine", "issued_odd_rms", "issued_midpoint_rms")
BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 912817, 20_000
PRACTICAL, EQUIVALENCE = .01, .01
BASE_THRESHOLDS = {"full": .10, "matched_high": .01}
HEX = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def exact_keys(value, expected):
    return type(value) is dict and set(value) == set(expected)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def logp(value):
    require(finite(value) and value <= 0., "expected a finite nonpositive log likelihood")
    return float(value)


def same_float(a, b):
    return struct.pack("!d", a) == struct.pack("!d", b)


def score_edges(scores):
    require(exact_keys(scores, ("stock", *SIGNS)), "expected exact stock/plus/minus score words")
    stock, plus, minus = (logp(scores[name]) for name in ("stock", *SIGNS))
    odd, even = (plus - minus) / 2., (plus - stock) / 2. + (minus - stock) / 2.
    require(finite(odd) and finite(even), "nonfinite symmetric score differences")
    return {"stock": stock, "plus": plus, "minus": minus, "odd": odd, "even": even}


def commitment(record):
    return sha256(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def checked_fits(fits):
    if exact_keys(fits, map(str, SEEDS)):
        fits = {seed: fits[str(seed)] for seed in SEEDS}
    require(exact_keys(fits, SEEDS) and all(type(seed) is int for seed in fits), "the fixed donor fit roster differs")
    return fits


def checked_roster(roster):
    require(type(roster) is list and len(roster) == 16, "expect all 16 original engineering sources")
    bands = {}
    for row in roster:
        require(exact_keys(row, ("id", "width")) and type(row["id"]) is str and HEX.fullmatch(row["id"])
                and row["id"] not in bands and type(row["width"]) is int and 2048 <= row["width"] <= 8128,
                "incorrect original roster identity or width")
        bands[row["id"]] = int(row["width"] > 4096)
    require(sum(bands.values()) == 8, "original roster must have eight articles in each width band")
    return bands


def _counts(ids, bands):
    return dict(zip(WIDTHS, (sum(bands[row] == band for row in ids) for band in range(2)), strict=True))


def _passed(counts):
    return sum(counts.values()) >= 12 and min(counts.values()) >= 6


def seal_rosters(roster, plans_by_seed):
    """Build the private ordered admission seal from physical booleans or in-memory plans."""
    bands, plans = checked_roster(roster), checked_fits(plans_by_seed)
    flags = {}
    for seed in SEEDS:
        require(exact_keys(plans[seed], bands), "physical fit changed the original engineering roster")
        flags[seed] = {}
        for article, value in plans[seed].items():
            value = value if type(value) is dict else value.admission()
            require(exact_keys(value, DOSES) and all(type(passed) is bool for passed in value.values()), "invalid sealed physical booleans")
            flags[seed][article] = value
    high = [article for article in bands if all(flags[seed][article]["high"] for seed in SEEDS)]
    low = [article for article in high if all(flags[seed][article]["low"] for seed in SEEDS)]
    ids = {"high": high, "low": low}
    counts = {dose: _counts(ids[dose], bands) for dose in DOSES}
    return {"roster_sha256": commitment(roster), "admitted_ids": ids, "counts_by_width": counts,
            "passed": {dose: _passed(counts[dose]) for dose in DOSES}}


def checked_seal(roster, seal):
    bands = checked_roster(roster)
    require(exact_keys(seal, ("roster_sha256", "admitted_ids", "counts_by_width", "passed"))
            and seal["roster_sha256"] == commitment(roster)
            and all(exact_keys(seal[name], DOSES) for name in ("admitted_ids", "counts_by_width", "passed")),
            "physical seal does not commit to the exact roster")
    high, low = (seal["admitted_ids"][dose] for dose in DOSES)
    require(all(type(ids) is list and all(type(article) is str and article in bands for article in ids)
                and ids == [article for article in bands if article in set(ids)] for ids in (high, low))
            and set(low) <= set(high), "physical seal contains a substituted or unordered article")
    for dose in DOSES:
        counts = _counts(seal["admitted_ids"][dose], bands)
        require(seal["counts_by_width"][dose] == counts and seal["passed"][dose] is _passed(counts),
                "physical seal contains an incorrect denominator or width decision")
    return bands


def capacity_summary(roster, seal):
    checked_seal(roster, seal)
    return {"engineering_articles": len(roster), "opaque_roster_sha256": seal["roster_sha256"],
            "admitted_by_width": {dose: seal["counts_by_width"][dose].copy() for dose in DOSES},
            "passed": seal["passed"].copy()}


def _cell(cell):
    require(exact_keys(cell, (*PATHS, *REMAINDERS, *GEOMETRY)), "score cell is missing its fixed fields")
    for path in ("native", "shadow"):
        values = cell[path]
        require(exact_keys(values, ("stock", *SIGNS, *PARTS)), "finite path envelope differs")
        calculated = score_edges({field: values[field] for field in ("stock", *SIGNS)})
        require(all(finite(values[part]) and same_float(calculated[part], values[part]) for part in PARTS),
                "native or shadow edit contrast failed arithmetic replay")
    require(exact_keys(cell["predicted"], PARTS) and all(map(finite, cell["predicted"].values())), "nonfinite VJP")
    for name, (left, right) in REMAINDERS.items():
        require(exact_keys(cell[name], PARTS)
                and all(finite(cell[name][part]) and same_float(cell[name][part], cell[left][part] - cell[right][part])
                        for part in PARTS), "a reported path remainder differed from its scores")
    cosine = cell["signed_gradient_cosine"]
    require((cosine is None or (finite(cosine) and -1. <= cosine <= 1.))
            and all(finite(cell[key]) and cell[key] >= 0. for key in GEOMETRY if key != "signed_gradient_cosine")
            and cell["issued_odd_rms"] > 0. and (cosine is None) == (cell["gradient_rms_dual"] == 0.), "invalid score-cell geometry")
    reconstructed = 0. if cosine is None else cosine * cell["gradient_rms_dual"] * cell["issued_odd_rms"]
    require(math.isclose(reconstructed, cell["predicted"]["odd"], abs_tol=1e-9, rel_tol=1e-9)
            and (cosine is not None or cell["predicted"]["even"] == 0.), "oracle geometry and odd projection disagree")
    parity = ("odd", "even")
    return [cell[path][part] for path in (*PATHS, *REMAINDERS) for part in parity] + [cell[key] for key in GEOMETRY]


def _read_records(roster, seal, records_by_seed):
    bands = checked_seal(roster, seal)
    require(seal["passed"]["high"], "the closed high physical gate authorizes no scored data")
    fixed = checked_fits(records_by_seed)
    admitted = seal["admitted_ids"]
    high, low = admitted["high"], set(admitted["low"]) if seal["passed"]["low"] else set()
    scored = {"high": high, "low": [article for article in high if article in low]}
    where = {dose: {article: i for i, article in enumerate(ids)} for dose, ids in scored.items()}
    shape = (len(SEEDS), len(DIRECTIONS), len(BANKS), len(HOSTS), (len(PATHS) + len(REMAINDERS)) * len(PARTS) + len(GEOMETRY))
    full = np.empty((len(high), len(SEEDS), len(BANKS), len(HOSTS)), dtype=np.float64)
    data = {dose: np.empty((len(ids), *shape), dtype=np.float64) for dose, ids in scored.items() if ids}
    reference = {}
    for fit, seed in enumerate(SEEDS):
        rows = fixed[seed]
        require(type(rows) is list and len(rows) == len(high), "score tape must cover every admitted high-dose article")
        for i, (row, article) in enumerate(zip(rows, high, strict=True)):
            require(exact_keys(row, ("id", "doses", "full_control")) and row["id"] == article
                    and exact_keys(row["doses"], ("high", "low") if article in low else ("high",))
                    and exact_keys(row["full_control"], BANKS), "score tape changed the sealed article or dose roster")
            for dose, by_direction in row["doses"].items():
                require(exact_keys(by_direction, DIRECTIONS), "score tape changed the three physical directions")
                for direction, name in enumerate(DIRECTIONS):
                    cell = by_direction[name]
                    require(exact_keys(cell, BANKS), "score tape changed the witness/editorial roster")
                    for bank, group in enumerate(BANKS):
                        require(exact_keys(cell[group], HOSTS), "score tape changed the native hosts")
                        for host, role in enumerate(HOSTS):
                            result = cell[group][role]
                            data[dose][where[dose][article], fit, direction, bank, host] = _cell(result)
                            for path in ("native", "shadow"):
                                stock = result[path]["stock"]
                                previous = reference.setdefault((article, role, path), stock)
                                require(same_float(previous, stock), "the fixed host stock failed exact repeat scoring")
            for bank, group in enumerate(BANKS):
                require(exact_keys(row["full_control"][group], HOSTS), "full native control banks have incorrect hosts")
                for host, role in enumerate(HOSTS):
                    score = logp(row["full_control"][group][role])
                    previous = reference.setdefault((article, group, role, "full"), score)
                    require(same_float(previous, score), "the native full residual control differed across fits")
                    full[i, fit, bank, host] = score - reference[article, role, "native"]
    width_indices = {dose: tuple(np.flatnonzero([bands[article] == band for article in ids]) for band in range(2))
                     for dose, ids in scored.items() if ids}
    return data, full, width_indices


def draws_by_width(indices):
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    return tuple(rng.integers(0, len(rows), size=(BOOTSTRAP_DRAWS, len(rows))) for rows in indices)


def _point(values, indices):
    width_fit = np.stack([values[rows].mean(axis=0) for rows in indices])
    return {"mean": float(width_fit.mean()), "by_fit": dict(zip(map(str, SEEDS), width_fit.mean(axis=0).tolist(), strict=True)),
            "by_width": dict(zip(WIDTHS, width_fit.mean(axis=1).tolist(), strict=True))}


def _resample(values, indices, draws):
    by_article = values.mean(axis=1)
    return sum(by_article[rows][take].mean(axis=1) for rows, take in zip(indices, draws, strict=True)) / 2.


def _pointwise(values, indices, draws):
    return _point(values, indices) | {"paired_pointwise_ci95": np.quantile(
        _resample(values, indices, draws), [.025, .975], method="linear").tolist()}


def _simultaneous(values, indices, draws):
    estimates, deviations, scales = {}, [], {}
    for metric in PRIMARY:
        array = values[metric]
        point = estimates[metric] = _point(array, indices)
        if metric == "squared_error_improvement_over_zero":
            del point["by_fit"]
        resampled = _resample(array, indices, draws)
        scale = float(np.std(resampled, ddof=0)) if np.ptp(resampled) > 0. else 0.
        scales[metric] = scale
        deviations.append((resampled - point["mean"]) / scale if scale > 0. else np.zeros_like(resampled))
    critical = float(np.quantile(np.max(np.abs(deviations), axis=0), .95, method="linear"))
    for metric, point in estimates.items():
        radius = critical * scales[metric]
        point.update(paired_simultaneous_ci95=[point["mean"] - radius, point["mean"] + radius],
                     bootstrap_sd=scales[metric])
    return estimates, critical


def _three_measures(bank_values, indices, draws):
    w, c = bank_values[..., 0], bank_values[..., 1]
    return {key: _pointwise(array, indices, draws) for key, array in (("W", w), ("C", c), ("W_minus_C", w - c))}


def _by_paths(data):
    return {path: {part: data[..., 2 * i + j] for j, part in enumerate(PARTS)}
            for i, path in enumerate((*PATHS, *REMAINDERS))}


def _edge_readout(parts):
    odd, even = parts["odd"], parts["even"]
    return (odd[..., 0] + odd[..., 1] + even[..., 0] - even[..., 1]) / 2.


def _dose_readout(data, indices, draws):
    by_path = _by_paths(data)
    cells = {}
    for path, parts in by_path.items():
        cells[path] = {name: {"odd": _three_measures(parts["odd"][:, :, i].mean(axis=-1), indices, draws),
                              "even": _three_measures(parts["even"][:, :, i].mean(axis=-1), indices, draws),
                              "one_edge": _three_measures(_edge_readout(parts)[:, :, i], indices, draws)}
                       for i, name in enumerate(DIRECTIONS)}
    geometry = {}
    for i, direction in enumerate(DIRECTIONS):
        geometry[direction] = {}
        for j, bank in enumerate(BANKS):
            geometry[direction][bank] = {}
            for k, measure in enumerate(GEOMETRY):
                values = data[:, :, i, j, :, data.shape[-1] - len(GEOMETRY) + k]
                observed = np.isfinite(values)
                totals = [values[rows][observed[rows]] for rows in indices]
                geometry[direction][bank][measure] = {"observed": int(observed.sum()), "possible": values.size,
                                                      "by_width_mean": dict(zip(WIDTHS, (
                    float(cells_at_width.mean()) if cells_at_width.size else None for cells_at_width in totals), strict=True))}
    return {"paths": cells, "geometry": geometry}


def _primary_arrays(data):
    out = {}
    for path, parts in _by_paths(data).items():
        means = parts["odd"].mean(axis=-1)
        specific = means[..., 0] - means[..., 1]
        out[path] = specific[..., 0] - specific[..., 1]
    nat, pred = (out[name].mean(axis=1) for name in ("native", "predicted"))
    improvement = nat ** 2 - (nat - pred) ** 2
    require(np.isfinite(improvement).all(), "paired squared errors are not finite")
    out["squared_error_improvement_over_zero"] = np.repeat(improvement[:, None], len(SEEDS), axis=1)
    require(np.allclose(out["native_minus_predicted"], out["shadow_minus_predicted"] + out["native_minus_shadow"],
                        atol=1e-12, rtol=1e-12), "paired remainder decomposition failed closure")
    return out


def classify(primary, controls):
    def material(item):
        return item["mean"] >= PRACTICAL and item["paired_simultaneous_ci95"][0] > 0. and all(
            value > 0. for value in item["by_fit"].values())

    def bounded(item):
        lower, upper = item["paired_simultaneous_ci95"]
        return -EQUIVALENCE < lower <= upper < EQUIVALENCE

    control_decisions = {name: {"floor": threshold, "passed": controls[name]["W_minus_C"]["mean"] >= threshold
                                and controls[name]["W_minus_C"]["paired_pointwise_ci95"][0] > 0.}
                         for name, threshold in BASE_THRESHOLDS.items()}
    calibrated = all(item["passed"] for item in control_decisions.values())
    native, predicted = (material(primary[name]) for name in ("native", "predicted"))
    residuals = {name: bounded(primary[name]) for name in (
        "native_minus_predicted", "shadow_minus_predicted", "native_minus_shadow")}
    better = primary["squared_error_improvement_over_zero"]["paired_simultaneous_ci95"][0] > 0.
    supported = native and predicted and better and all(residuals.values())
    if not calibrated:
        decision = "positive_native_gap_without_control_calibration" if native else "unresolved_control_calibration"
    elif not native:
        decision = "native_gap_not_established"
    elif supported:
        decision = "first_order_account_supported"
    elif not residuals["shadow_minus_predicted"] or not residuals["native_minus_shadow"]:
        decision = "finite_or_precision_remainder_not_bounded"
    else:
        decision = "oracle_prediction_gate_not_met"
    return {"status": decision, "native_gap_passed": native, "oracle_gap_passed": predicted, "error_improvement_passed": better,
            "matched_control_calibrated": calibrated, "controls": control_decisions, "remainders_bounded": residuals,
            "first_order_account_passed": calibrated and supported}


def summarize(roster, seal, records_by_seed):
    """Verify order, score replay and sealed dose membership. Export aggregate values only."""
    data, full, indices = _read_records(roster, seal, records_by_seed)
    high = data["high"]
    draws = {dose: draws_by_width(bands) for dose, bands in indices.items()}
    primary, critical = _simultaneous(_primary_arrays(high), indices["high"], draws["high"])
    matched_high = _edge_readout(_by_paths(high)["native"])[:, :, DIRECTIONS.index("B")]
    controls = {name: _three_measures(values, indices["high"], draws["high"]) for name, values in (
        ("full", (full[..., 0] - full[..., 1]) / 2.), ("matched_high", matched_high))}
    dose_results = {dose: _dose_readout(array, indices[dose], draws[dose]) for dose, array in data.items()}
    if "low" in data:
        dose_results["low"]["primary_contrast_descriptive_pointwise"] = {
            name: _pointwise(values, indices["low"], draws["low"]) for name, values in _primary_arrays(data["low"]).items()
            if name in PRIMARY}
        del dose_results["low"]["primary_contrast_descriptive_pointwise"]["squared_error_improvement_over_zero"]["by_fit"]
    return {"study": STUDY, "development_only": True, "scope": "one_frozen_reader_three_fixed_silu256_donor_fits",
            "capacity": capacity_summary(roster, seal), "fit_seeds": list(SEEDS), "common_stock_exact": True,
            "full_base_control_repeat_exact": True, "primary_high": primary, "positive_controls": controls,
            "dose_results": dose_results, "decision": classify(primary, controls),
            "bootstrap": {"draws": BOOTSTRAP_DRAWS, "generator": "PCG64", "seed": BOOTSTRAP_SEED,
                          "unit": "whole_article_resampled_inside_width", "six_metric_scaled_max_critical": critical,
                          "fixed_fits_averaged_within_article": True},
            "individual_outcomes_exported": False, "fresh_role_opened": False}
