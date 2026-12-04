"""Fit held-source forecasts from two donor fits without recipient late profiles."""

from dataclasses import dataclass

import numpy as np

from coordinate_procrustes import NOMINAL_CUT, identified_map


SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
METHODS = ("identity", "full", "chord_quarter", "polar_quarter", "scrambled_matched")
PRIMARY = METHODS[2:4]
ALPHA = .25
PRACTICAL_GAIN = .01
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 903627
SCRAMBLE_SEED = 903641
NUMERIC_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Forecast:
    values: np.ndarray
    technical: dict


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _profile_input(values):
    return (isinstance(values, np.ndarray) and values.dtype == np.float64
            and np.isfinite(values).all() and np.all((values >= 0) & (values <= 1)))


def _paired_distance_scale(x, y):
    """Pool same-family within-donor-fit distances; exclude all cross-fit pairs."""
    n = x.shape[1]
    i, j = np.triu_indices(n, 1)
    early = np.linalg.norm(x[:, i] - x[:, j], axis=-1)
    late = np.linalg.norm(y[:, i] - y[:, j], axis=-1)
    denom = float(np.sum(np.square(early)))
    scale = float(np.sum(early * late) / denom) if denom > 0 else 0.
    return (scale if np.isfinite(scale) and scale > 0 else None), early.size


def _polar_quarter(q):
    d = q.shape[0]
    identity = np.eye(d)
    chord = (1 - ALPHA) * identity + ALPHA * q
    u, singular, vt = np.linalg.svd(chord, full_matrices=True)
    polar = u @ vt
    error = float(np.max(np.abs(polar.T @ polar - identity)))
    factor_error = float(np.max(np.abs(polar.T @ chord - (vt.T * singular) @ vt)))
    require(float(singular[-1]) >= 1 - 2 * ALPHA - NUMERIC_TOLERANCE and error <= NUMERIC_TOLERANCE
            and factor_error <= NUMERIC_TOLERANCE, "quartered polar factor failed its numerical audit")
    return chord, polar, {"minimum_chord_singular_value": float(singular[-1]),
                          "polar_max_orthogonality_error": error,
                          "polar_max_positive_factor_error": factor_error}


def _fit_rotation(x, y):
    d = x.shape[-1]
    cross = x.reshape(-1, d).T @ y.reshape(-1, d)
    decomposition = np.linalg.svd(cross, full_matrices=True)
    result = identified_map(decomposition, NOMINAL_CUT)
    return result.matrix if result.status == "identified" else None, {
        "status": result.status, "rank": result.rank,
        "smallest_relative_singular_value": result.smallest_relative_singular_value,
        "minimum_null_overlap": result.null_overlap_minimum,
    }


def _donor_maps(data, permutation):
    x, y = data[:, 0], data[:, 1]
    old_mean, new_mean = x.mean(axis=(0, 1)), y.mean(axis=(0, 1))
    scale, pairs = _paired_distance_scale(x, y)
    a, b = x - old_mean, y - new_mean
    q, paired_audit = _fit_rotation(a, b)
    scrambled_control, control_audit = _fit_rotation(a, b[np.arange(len(b))[:, None], permutation])
    return old_mean, new_mean, scale, q, scrambled_control, {
        "distance_scale": scale, "within_fit_donor_distance_pairs": pairs, "shared_donor_rows_per_age": a.shape[0] * a.shape[1],
        "paired_map": paired_audit, "scrambled_map": control_audit,
    }


def _scrambled_indices(strata):
    groups = tuple(np.flatnonzero(strata == label) for label in np.unique(strata))
    require(all(len(group) >= 2 for group in groups), "fixed scramble needs at least two families per donor stratum")
    rng = np.random.Generator(np.random.PCG64(SCRAMBLE_SEED))
    indices = np.tile(np.arange(len(strata)), (len(SEEDS), 1))
    for row in indices:
        for group in groups:
            row[group] = rng.permutation(group)
    require(np.all(strata[indices] == strata), "a donor scramble crossed source strata")
    return indices


def _matched_control(identity, desired_move, raw_control_move):
    want = np.linalg.norm(desired_move, axis=-1)
    available = np.linalg.norm(raw_control_move, axis=-1)
    unresolved = int(np.count_nonzero((available == 0) & (want > 0)))
    if unresolved:
        return None, None, unresolved
    matched = identity + raw_control_move * np.divide(
        want, available, out=np.zeros_like(want), where=available > 0)[:, None]
    discrepancy = float(np.max(np.abs(np.linalg.norm(matched - identity, axis=-1) - want)))
    require(discrepancy <= NUMERIC_TOLERANCE, "matched scramble failed represented per-family dose audit")
    return matched, discrepancy, 0


def forecast(donor, strata, recipient_early, *, seeds=SEEDS, arms=ARMS):
    """Estimate and issue five frozen forecasts. Recipient late data are absent."""
    require(tuple(seeds) == SEEDS and tuple(arms) == ARMS, "original three-fit arm order required")
    require(_profile_input(donor) and donor.ndim == 5 and donor.shape[:3] == (3, 2, 2)
            and donor.shape[3] >= 4 and donor.shape[4] >= 2, "invalid exact donor profile cube")
    n, d = donor.shape[-2:]
    require(isinstance(strata, np.ndarray) and strata.dtype.kind in "iu" and strata.shape == (n,),
            "invalid donor stratum vector")
    require(_profile_input(recipient_early) and recipient_early.ndim == 4
            and recipient_early.shape[:2] == (3, 2) and recipient_early.shape[2] >= 2
            and recipient_early.shape[3] == d, "invalid recipient age-192 profile cube")
    all_indices = _scrambled_indices(strata)
    values = np.full((3, 2, len(METHODS), *recipient_early.shape[-2:]), np.nan, dtype=np.float64)
    technical = []
    for f, seed in enumerate(seeds):
        donors = [i for i in range(len(seeds)) if i != f]
        for a, arm in enumerate(arms):
            old_mean, new_mean, scale, q, scramble, audit = _donor_maps(donor[donors, a], all_indices[donors])
            closure, control_error, zero_directions = None, None, 0
            method_status = dict.fromkeys(METHODS, "unresolved_donor_scale")
            if scale is not None:
                z = (recipient_early[f, a] - old_mean) * scale
                identity = new_mean + z
                values[f, a, 0] = identity
                method_status = {"identity": "issued", **dict.fromkeys(METHODS[1:], "unresolved_paired_map")}
                if q is not None:
                    chord, polar, polar_audit = _polar_quarter(q)
                    audit.update(polar_audit)
                    full = new_mean + z @ q
                    quarter = new_mean + z @ chord
                    retracted = new_mean + z @ polar
                    values[f, a, 1:4] = full, quarter, retracted
                    method_status.update(dict.fromkeys(METHODS[1:4], "issued"))
                    closure = float(np.max(np.abs(quarter - identity - ALPHA * (full - identity))))
                    require(closure <= NUMERIC_TOLERANCE, "quarter chord algebra failed on issued forecasts")
                    method_status["scrambled_matched"] = "unresolved_scrambled_map"
                    if scramble is not None:
                        control, control_error, zero_directions = _matched_control(
                            identity, quarter - identity, z @ scramble - z)
                        method_status["scrambled_matched"] = "unresolved_scrambled_direction"
                        if control is not None:
                            values[f, a, 4] = control
                            method_status["scrambled_matched"] = "issued"
            technical.append({"recipient_seed": int(seed), "arm": arm, "donor_seeds": [int(seeds[i]) for i in donors],
                              "method_status": method_status, "scrambled_zero_direction_rows": zero_directions,
                              "scrambled_match_max_move_norm_error": control_error,
                              "quarter_chord_max_identity_error": closure,
                              "candidate_coordinates_outside_unit_interval": {
                                  method: int(np.count_nonzero((items < 0) | (items > 1)))
                                  if method_status[method] == "issued" else None
                                  for method, items in zip(METHODS, values[f, a], strict=True)},
                              **audit})
    values.setflags(write=False)
    return Forecast(values, {"methods": list(METHODS), "alpha": ALPHA, "scramble_seed": SCRAMBLE_SEED,
                             "recipient_late_loaded_at_forecast_issue": False, "fitted_on": "HotpotQA donor fits only",
                             "geometry_only": True, "cells": technical})


def _gain(loss):
    baseline = float(loss[0])
    return [float(1 - value / baseline) if baseline > 0 and np.isfinite(value) else None for value in loss]


def _root(loss):
    return [float(np.sqrt(value)) if np.isfinite(value) else None for value in loss]


def _paired_intervals(family_loss, folds, observed, draws):
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    groups = tuple(np.flatnonzero(folds == fold) for fold in (0, 1))
    resamples = np.column_stack([indices[rng.integers(0, len(indices), (draws, len(indices)))]
                                 for indices in groups])
    error = []
    undefined = 0
    for i in range(0, draws, 512):
        loss = family_loss[resamples[i:i + 512]].mean(axis=1)
        nonzero = loss[:, 0] > 0
        undefined += int(np.count_nonzero(~nonzero))
        error.append((1 - loss[nonzero, 1:] / loss[nonzero, :1]) - observed[None, 1:])
    if undefined:
        return {}, undefined
    error = np.concatenate(error, axis=0)
    primary_cols = [METHODS.index(method) - 1 for method in PRIMARY]
    primary_valid = np.isfinite(error[:, primary_cols]).all()
    threshold = (float(np.quantile(np.max(np.abs(error[:, primary_cols]), axis=1), .95, method="higher"))
                 if primary_valid else None)
    intervals = {name: [float(observed[k] + np.quantile(error[:, k - 1], .025)),
                        float(observed[k] + np.quantile(error[:, k - 1], .975))]
                 for k, name in enumerate(METHODS) if k and name not in PRIMARY
                 and np.isfinite(observed[k])}
    intervals.update({name: [float(observed[k] - threshold), float(observed[k] + threshold)]
                      for k, name in enumerate(METHODS) if name in PRIMARY and primary_valid})
    return intervals, 0


def score_forecasts(predictions, recipient_late, *, recipient_folds, technical,
                    seeds=SEEDS, arms=ARMS, draws=BOOTSTRAP_DRAWS):
    """Score separately authenticated forecast bytes against the age-256 owner tape."""
    require(tuple(seeds) == SEEDS and tuple(arms) == ARMS and type(draws) is int and draws >= 2,
            "invalid registered state order or bootstrap count")
    require(technical["methods"] == list(METHODS) and technical["alpha"] == ALPHA
            and technical["recipient_late_loaded_at_forecast_issue"] is False
            and len(technical["cells"]) == 6, "forecast method seal differs")
    require(_profile_input(recipient_late) and recipient_late.ndim == 4 and recipient_late.shape[:2] == (3, 2)
            and isinstance(predictions, np.ndarray) and predictions.dtype == np.float64
            and predictions.shape == (3, 2, len(METHODS), *recipient_late.shape[-2:])
            and recipient_late.shape[-2] >= 2, "invalid frozen forecast or late cube")
    n = recipient_late.shape[-2]
    require(isinstance(recipient_folds, np.ndarray) and recipient_folds.dtype.kind in "iu"
            and recipient_folds.shape == (n,) and np.all((recipient_folds == 0) | (recipient_folds == 1))
            and n % 2 == 0 and np.count_nonzero(recipient_folds == 0) == n // 2,
            "recipient bootstrap folds fail the balanced archived partition")
    losses = np.square(predictions - recipient_late[:, :, None]).mean(axis=-1)
    looks = []
    issued = dict.fromkeys(METHODS, 0)
    for row, (f, a) in zip(technical["cells"], np.ndindex((3, 2)), strict=True):
        require(row["recipient_seed"] == seeds[f] and row["arm"] == arms[a]
                and row["donor_seeds"] == [seed for i, seed in enumerate(seeds) if i != f],
                "held recipient fit leaked into the donor register")
        disposition = row["method_status"]
        require(set(disposition) == set(METHODS), "forecast method-status register differs")
        for method, expected in zip(METHODS, predictions[f, a], strict=True):
            complete = disposition[method] == "issued"
            require(np.isfinite(expected).all() if complete else np.isnan(expected).all(),
                    "sealed forecast cells must be complete or explicitly unresolved")
            issued[method] += complete
        loss = losses[f, a].mean(axis=-1)
        looks.append({"recipient_seed": int(seeds[f]), "arm": arms[a],
                      "held_rms_auc": dict(zip(METHODS, _root(loss), strict=True)),
                      "identity_sse_reduction_fraction": dict(zip(METHODS, _gain(loss), strict=True))})
    fit_loss = losses.mean(axis=(1, 3))
    fit_gains = {int(seed): dict(zip(METHODS, _gain(loss), strict=True))
                 for seed, loss in zip(seeds, fit_loss, strict=True)}
    arm_loss = losses.mean(axis=(0, 3))
    arm_summaries = {
        arm: {"held_rms_auc": dict(zip(METHODS, _root(loss), strict=True)),
              "identity_sse_reduction_fraction": dict(zip(METHODS, _gain(loss), strict=True))}
        for arm, loss in zip(arms, arm_loss, strict=True)
    }
    family_loss = losses.mean(axis=(0, 1)).T
    mean_loss = family_loss.mean(axis=0)
    pooled_gain = _gain(mean_loss)
    interval, undefined = (_paired_intervals(family_loss, recipient_folds, np.asarray(pooled_gain, dtype=np.float64), draws)
                           if pooled_gain[0] is not None else ({}, draws))
    decisions = {}
    for name in PRIMARY:
        i = METHODS.index(name)
        positive = sum(fit[name] is not None and fit[name] > 0 for fit in fit_gains.values())
        decisions[name] = {
            "positive_held_fit_means": positive,
            "passed": bool(not undefined and name in interval and interval[name][0] > 0
                           and pooled_gain[i] >= PRACTICAL_GAIN and positive == len(seeds)),
        }
    return {"geometry_only": True, "target_families": n, "coordinate_count": recipient_late.shape[3],
            "recipient_bootstrap_fold_sizes": [n // 2, n // 2],
            "held_fit_arms": looks, "fixed_fit_pooled_gains": fit_gains,
            "fixed_arm_pooled_geometry": arm_summaries, "primary_methods": list(PRIMARY),
            "forecast_complete_fit_arm_cells": issued, "required_fit_arm_cells": 6,
            "pooled_held_rms_auc": dict(zip(METHODS, _root(mean_loss), strict=True)),
            "pooled_identity_sse_reduction_fraction": dict(zip(METHODS, pooled_gain, strict=True)),
            "paired_whole_family_pcg64_seed": BOOTSTRAP_SEED, "paired_whole_family_draws": draws,
            "bootstrap_status": "computed" if not undefined else "undefined_zero_identity_error",
            "undefined_identity_bootstrap_draws": undefined,
            "simultaneous_primary_and_pointwise_secondary_intervals": interval,
            "practical_gain_fraction": PRACTICAL_GAIN, "decision_by_method": decisions,
            "joint_decision_passed": all(item["passed"] for item in decisions.values())}
