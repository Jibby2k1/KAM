"""Generated-tested, geometry-only held alignment of paired profile cubes."""

from dataclasses import dataclass

import numpy as np


RANK_CUTS = (1e-9, 1e-8, 1e-7)
NOMINAL_CUT = RANK_CUTS[1]
COMPLEMENT_CUT = 1e-8
NULL_DRAWS = 256
NULL_SEED = 901311
PRACTICAL_FRACTION = 0.10
GEOMETRY_ARMS = ("top4-linear", "top4-silu")


@dataclass(frozen=True)
class Alignment:
    matrix: np.ndarray | None
    rank: int
    largest_singular_value: float
    smallest_relative_singular_value: float | None
    null_overlap_minimum: float | None
    status: str


def _cross_svd(x, y):
    return np.linalg.svd(x.T @ y, full_matrices=True)


def identified_map(svd, cut=NOMINAL_CUT):
    """Polar map on retained singular pairs; nearest-to-I orthogonal completion."""
    u, singular, vt = svd
    d = singular.size
    leading = float(singular[0])
    ratio = singular / leading if leading else np.zeros(d, dtype=np.float64)
    rank = int(np.count_nonzero(ratio > cut))
    if rank == 0:
        return Alignment(np.eye(d), 0, leading, float(ratio[-1]) if leading else None,
                         1.0, "no_identified_reorientation")
    matrix = u[:, :rank] @ vt[:rank]
    minimum = None
    if rank < d:
        u0, v0 = u[:, rank:], vt[rank:].T
        cu, cs, cvt = np.linalg.svd(u0.T @ v0, full_matrices=True)
        minimum = float(cs[-1])
        if minimum <= COMPLEMENT_CUT:
            return Alignment(None, rank, leading, float(ratio[-1]), minimum,
                             "unresolved_identity_completion")
        matrix += u0 @ (cu @ cvt) @ v0.T
    if not np.allclose(matrix.T @ matrix, np.eye(d), rtol=0, atol=1e-12):
        raise ArithmeticError("represented alignment is not orthogonal")
    return Alignment(matrix, rank, leading, float(ratio[-1]), minimum, "identified")


def _fit_held(x, y, fit, held, scale):
    x_bar, y_bar = x[fit].mean(axis=0), y[fit].mean(axis=0)
    return (x[fit] - x_bar, y[fit] - y_bar, (x[held] - x_bar) * scale,
            y[held] - y_bar)


def _mse(x, y, matrix=None):
    delta = (x if matrix is None else x @ matrix) - y
    return float(np.mean(np.square(delta)))


def _gain(identity, aligned):
    return 1.0 - aligned / identity if identity > 0 and aligned is not None else None


def _stratified_permutations(labels, generator, draws):
    groups = tuple(np.flatnonzero(labels == label) for label in np.unique(labels))
    if all(len(group) <= 1 for group in groups):
        raise ValueError("correspondence null needs a permutable stratum")
    permutations = np.tile(np.arange(len(labels)), (draws, 1))
    for row in permutations:
        for group in groups:
            row[group] = generator.permutation(group)
    return permutations


def _null_scores(x_fit, y_fit, x_held, y_held, permutations, identity):
    gains = []
    for order in permutations:
        fit = identified_map(_cross_svd(x_fit, y_fit[order]))
        if fit.matrix is not None and identity > 0:
            gains.append(_gain(identity, _mse(x_held, y_held, fit.matrix)))
    return np.asarray(gains, dtype=np.float64)


def _order95(values):
    return float(np.quantile(values, .95, method="higher")) if values.size else None


def _projection_summary(x, y):
    """Axes are mean AUC and half the shallow-minus-deep mean AUC."""
    d = x.shape[1]
    half_mirror = d // 4
    levels = np.tile(np.repeat((1., -1.), half_mirror), 2)
    axes = np.column_stack((np.ones(d), levels)) / np.sqrt(d)
    delta = y - x
    pdelta = delta @ axes
    full = float(np.sum(delta * delta))
    pfull = float(np.sum(pdelta * pdelta))
    return {"centroid_early_auc": (x.mean(axis=0) @ axes / np.sqrt(d)).tolist(),
            "centroid_late_auc": (y.mean(axis=0) @ axes / np.sqrt(d)).tolist(),
            "full_rms_move_auc": float(np.sqrt(full / delta.size)),
            "projection_motion_squared_fraction": pfull / full if full > 0 else None}


def _audits(x, y, identity, maps):
    result = []
    for cut, model in zip(RANK_CUTS, maps, strict=True):
        mse = _mse(x, y, model.matrix) if model.matrix is not None else None
        result.append({"relative_rank_cut": cut, "rank": model.rank,
                       "largest_singular_value": model.largest_singular_value,
                       "smallest_relative_singular_value": model.smallest_relative_singular_value,
                       "null_minimum_overlap": model.null_overlap_minimum,
                       "status": model.status, "held_rms_auc": float(np.sqrt(mse)) if mse is not None else None,
                       "identity_sse_reduction_fraction": _gain(identity, mse)})
    return result


def _validate(profiles, strata, folds, scales):
    if (not isinstance(profiles, np.ndarray) or profiles.ndim != 5
            or profiles.shape[1] != len(GEOMETRY_ARMS) or profiles.shape[2] < 2
            or profiles.shape[-1] < 4 or profiles.shape[-1] % 4
            or profiles.dtype != np.float64 or not np.isfinite(profiles).all()
            or np.any((profiles < 0) | (profiles > 1))):
        raise ValueError("expected valid fit × arm × age × family × mirror-layer-head AUC cube")
    f, a, t, n, _ = profiles.shape
    if (not isinstance(strata, np.ndarray) or strata.shape != (n,) or strata.dtype.kind not in "iu"
            or len(folds) != 2 or any(not isinstance(fold, np.ndarray) or fold.ndim != 1
                or len(fold) < 2 or fold.dtype.kind not in "iu" or np.any(fold[1:] <= fold[:-1]) for fold in folds)
            or not np.array_equal(np.sort(np.concatenate(folds)), np.arange(n))):
        raise ValueError("two fixed sorted folds must partition the archive exactly")
    if (not isinstance(scales, np.ndarray) or scales.shape != (f, a, t - 1, 2)
            or not np.isfinite(scales).all() or np.any(scales <= 0)):
        raise ValueError("each fixed held cell needs a positive archived fitter-fold scale")


def _register_cell(parts, other, maps, permutations, held_x, held_y):
    fit_x, fit_y, held_x_centered, held_y_centered = parts
    identity_mse = _mse(held_x_centered, held_y_centered)
    own = _audits(held_x_centered, held_y_centered, identity_mse, maps)
    opposite = _audits(held_x_centered, held_y_centered, identity_mse, other)
    reference = _null_scores(fit_x, fit_y, held_x_centered, held_y_centered, permutations, identity_mse)
    nominal = own[1]["identity_sse_reduction_fraction"]
    ref95 = _order95(reference)
    passes = (len(reference) == len(permutations) and nominal is not None
              and all(row["status"] == "identified" and row["identity_sse_reduction_fraction"] >= PRACTICAL_FRACTION
                      and row["identity_sse_reduction_fraction"] > ref95 for row in own))
    return {"held_families": len(held_x), "fit_families": len(fit_x),
            "identity": {"held_rms_auc": float(np.sqrt(identity_mse))},
            "own_map": own, "opposite_arm_map": opposite,
            "own_minus_opposite_reduction_fraction": (
                nominal - opposite[1]["identity_sse_reduction_fraction"]
                if nominal is not None and opposite[1]["identity_sse_reduction_fraction"] is not None else None),
            "correspondence_reference": {"draws": len(permutations), "valid_draws": len(reference),
                                         "median": float(np.median(reference)) if len(reference) else None,
                                         "p95": ref95,
                                         "strictly_below_observed": (
                                             int(np.count_nonzero(reference < nominal)) if nominal is not None else None)},
            "projection": _projection_summary(held_x, held_y),
            "passes_alignment_screen": bool(passes)}


def analyze_panel(profiles, strata, folds, scales, *, seeds, arms, ages, draws=NULL_DRAWS):
    """Accept validated owner-profile arrays; return per-cell summaries only."""
    _validate(profiles, strata, folds, scales)
    f, _, t, n, d = profiles.shape
    if (len(seeds) != f or len(set(seeds)) != f or len(ages) != t or sorted(set(ages)) != list(ages)
            or tuple(arms) != GEOMETRY_ARMS or type(draws) is not int or draws < 2):
        raise ValueError("state identities or null draw count are malformed")
    rng = np.random.Generator(np.random.PCG64(NULL_SEED))
    permutations = tuple(_stratified_permutations(strata[folds[1 - held]], rng, draws) for held in range(2))
    transitions = tuple(f"{earlier}-{later}" for earlier, later in zip(ages[:-1], ages[1:], strict=True))
    cells = []
    for f_idx, seed in enumerate(seeds):
        for t_idx, transition in enumerate(transitions):
            for h, held in enumerate(folds):
                by_arm = profiles[f_idx, :, t_idx:t_idx + 2]
                args = [
                    _fit_held(x, y, folds[1-h], held, scales[f_idx, a_idx, t_idx, h])
                    for a_idx, (x, y) in enumerate(by_arm)
                ]
                decompositions = [_cross_svd(part[0], part[1]) for part in args]
                maps = [[identified_map(svd, cut) for cut in RANK_CUTS] for svd in decompositions]
                for a_idx, arm in enumerate(arms):
                    result = _register_cell(args[a_idx], maps[1-a_idx], maps[a_idx], permutations[h],
                                            by_arm[a_idx, 0, held], by_arm[a_idx, 1, held])
                    cells.append({"seed": int(seed), "arm": arm, "transition": transition,
                                  "held_fold": h, "fitter_fold": 1-h,
                                  "archived_scale": float(scales[f_idx, a_idx, t_idx, h]), **result})
    late = [cell for cell in cells if cell["transition"] == transitions[-1]]
    count = sum(cell["passes_alignment_screen"] for cell in late)
    return {"scope": "geometry_only_already_scored_profile_archive",
            "families": n, "coordinates": d, "fit_seeds": list(map(int, seeds)),
            "arms": list(arms), "ages": list(map(int, ages)), "transitions": list(transitions),
            "rank_cuts": list(RANK_CUTS), "complement_minimum_overlap_required": COMPLEMENT_CUT,
            "same_stratum_pcg64_seed": NULL_SEED, "same_stratum_draws_per_held_fold": draws,
            "practical_identity_sse_reduction_fraction": PRACTICAL_FRACTION,
            "late_screen": {"transition": transitions[-1], "passed_cells": count, "total_cells": len(late),
                            "all_fixed_cells_pass": count == len(late)},
            "cells": cells}


def analyze_frozen(panel):
    """Structural identity with the published FrozenProfiles object."""
    result = analyze_panel(panel.profiles, panel.strata, panel.folds, panel.scales,
                           seeds=panel.seeds, arms=panel.arms, ages=panel.ages)
    return {"archive": panel.safe_scope(), **result}
