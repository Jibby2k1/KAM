"""Fixed proposal schedule and independently enclosed E577 trial bounds."""

from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from outward import (add_all, demand, dot_interval, exact, lower, minus, multiply,
                     plus, positive_scale, radius_at, square, sum_out, upper, widen)

TEMPERATURES = (5e-3, 5e-4, 5e-5)
CALLS_PER_TEMPERATURE = 32
THRESHOLD_SCALE = 0.01
RELATIVE_EIGEN_FLOOR = 2.0**-24
ABSOLUTE_EIGEN_FLOOR = 2.0**-30
TARGET = 0.02


def ordered_groups(strata, quotas):
    demand(all(type(q) is int and q > 0 for q in quotas.values()) and quotas, "integer-positive-quotas")
    groups = tuple((np.asarray([i for i, s in enumerate(strata) if s == g], dtype=np.intp), q)
                   for g, q in sorted(quotas.items()))
    demand(all(q <= len(rows) for rows, q in groups), "stratum-capacity")
    return groups


def top_value_sum(values, groups):
    """Return only the value of the support function, never a maximizing roster."""
    return float(sum(np.sort(values[rows])[-q:].sum() for rows, q in groups))


def top_interval(p, groups):
    pieces_lo, pieces_hi = [], []
    for rows, q in groups:
        pieces_lo.append(sum_out(np.sort(p[0][rows])[-q:], 0, False))
        pieces_hi.append(sum_out(np.sort(p[1][rows])[-q:], 0, True))
    return sum_out(pieces_lo, 0, False), sum_out(pieces_hi, 0, True)


def enclosed_trial(K, cross, K_radius, cross_radius, D, groups, ridge):
    """The ideal K/B truth lies within the supplied componentwise radii."""
    m = cross.shape[1]
    demand(D.shape == cross.shape and K.shape == (len(D), len(D)) and np.isfinite(D).all(),
           "trial-shape")
    l1 = sum_out(abs(D), 0, True)
    KD = dot_interval(K, D)
    KD = widen(KD, upper(K_radius[:, None] * l1[None, :]))
    cross_bounds = widen(exact(cross), cross_radius)
    contrast = minus(cross_bounds, KD)
    square_targets = positive_scale(add_all(square(contrast), 1), m)
    support = positive_scale(top_interval(square_targets, groups), ridge)
    energy = positive_scale(add_all(add_all(multiply(exact(D), KD), 0), 0), m)
    trial = plus(energy, support)
    demand(all(np.isfinite(x) for x in trial) and trial[0] <= trial[1], "finite-trial-enclosure")
    return [float(v) for v in trial]


def proposal_bounds(groups, n):
    # The exact feasible lower-bound design is constant weight q/m on each fiber.
    active = np.asarray(sorted(int(i) for rows, _ in groups for i in rows), dtype=np.intp)
    demand(len(active) == len(set(active)) > 0 and max(active) < n, "disjoint-active-fibers")
    lookup = {int(i): j for j, i in enumerate(active)}
    local = tuple((np.asarray([lookup[int(i)] for i in rows], dtype=np.intp), q) for rows, q in groups)
    uniform = np.zeros(len(active), dtype=np.float64)
    for rows, q in local:
        uniform[rows] = q / len(rows)
    return active, local, uniform


def uniform_trial(K, cross, groups, ridge):
    active, _, weight = proposal_bounds(groups, len(K))
    D = np.zeros_like(cross)
    D[active] = np.linalg.solve(K[np.ix_(active, active)] + np.diag(ridge / weight), cross[active])
    return D


def uniform_fractional_lower(K, cross, K_radius, cross_radius, D, groups, ridge):
    """Lower enclosure on the fractional optimum via one rational feasible design."""
    m = cross.shape[1]
    active, _, _ = proposal_bounds(groups, len(K))
    active_only = np.zeros(len(K), dtype=bool)
    active_only[active] = True
    demand(not np.any(D[~active_only]), "inactive-trial-leakage")
    l1 = sum_out(abs(D), 0, True)
    KD = widen(dot_interval(K, D), upper(K_radius[:, None] * l1[None, :]))
    energy = add_all(add_all(multiply(exact(D), KD), 0), 0)
    cross_term = add_all(add_all(multiply(exact(D), widen(exact(cross), cross_radius)), 0), 0)
    penalty = exact(0.0)
    for rows, q in groups:
        squared = add_all(add_all(square(exact(D[rows])), 0), 0)
        factor = multiply(exact(ridge), positive_scale(exact(float(len(rows))), float(q)))
        penalty = plus(penalty, multiply(squared, factor))
    trial = positive_scale(minus(minus(multiply(exact(2.0), cross_term), energy), penalty), m)
    return max(0.0, float(trial[0]))


class StageCap(Exception):
    pass


def optimized_trial(K, cross, groups, ridge, start, deadline):
    """Joint convex softplus epigraph approximation. Certificate never trusts convergence."""
    active, local, _ = proposal_bounds(groups, len(K))
    # Clipping eigen tails changes the proposal space only. Certification uses the original K interval.
    lam, basis = np.linalg.eigh(K[np.ix_(active, active)])
    retained = lam > max(ABSOLUTE_EIGEN_FLOOR, RELATIVE_EIGEN_FLOOR * float(lam[-1]))
    if not np.any(retained):
        return start, {"proposal_axes": 0, "smoothed_calls": [], "status": "zero_retained_eigenaxis"}
    root_lam = np.sqrt(lam[retained])
    vectors = basis[:, retained]
    F, projector_to_D = vectors * root_lam, vectors / root_lam
    Z = F.T @ start[active]
    m = cross.shape[1]
    shape = Z.shape
    n_Z = Z.size
    source = cross[active]
    # Each fiber appears once. These arrays hold positions internally only.
    by_row = np.empty(len(F), dtype=np.intp)
    quota = np.asarray([q for _, q in local], dtype=np.float64)
    for g, (idx, _) in enumerate(local):
        by_row[idx] = g
    p0 = np.square(source - F @ Z).mean(axis=1) / ridge
    mu = np.array([np.median(p0[idx]) for idx, _ in local])
    state = np.r_[Z.ravel(), mu / THRESHOLD_SCALE]
    best_Z = Z.copy()
    best_value = float(np.square(Z).sum()) / m + top_value_sum(p0, local)
    calls = []
    method_status = []
    for tau in TEMPERATURES:
        count = 0
        scanned_state = state.copy()
        scanned_value = float("inf")

        def objective(flat):
            nonlocal count, scanned_state, scanned_value, best_Z, best_value
            if count >= CALLS_PER_TEMPERATURE or perf_counter() > deadline:
                raise StageCap
            count += 1
            z = flat[:n_Z].reshape(shape)
            mu_values = flat[n_Z:] * THRESHOLD_SCALE
            residual = source - F @ z
            p = np.square(residual).mean(axis=1) / ridge
            t = (p - mu_values[by_row]) / tau
            z_energy = float(np.square(z).sum()) / m
            out = z_energy + float(quota @ mu_values + tau * np.logaddexp(0.0, t).sum())
            nominal = z_energy + top_value_sum(p, local)
            weights = expit(t)
            z_grad = (2.0 / m) * (z - F.T @ (residual * weights[:, None]) / ridge)
            mu_grad = THRESHOLD_SCALE * (quota - np.bincount(by_row, weights=weights, minlength=len(quota)))
            grad = np.r_[z_grad.ravel(), mu_grad]
            demand(np.isfinite(out) and np.isfinite(grad).all(), "finite-smoothed-proposal")
            if nominal < best_value:
                best_value, best_Z = nominal, z.copy()
            if out < scanned_value:
                scanned_value, scanned_state = out, flat.copy()
            return out, grad

        if perf_counter() > deadline:
            method_status.append("deadline_before_stage")
            break
        try:
            result = minimize(objective, state, jac=True, method="L-BFGS-B",
                              options={"maxiter": 24, "maxls": 12, "ftol": 1e-10, "gtol": 1e-8})
            method_status.append("converged_reported" if result.success else "stopped_with_trial")
        except StageCap:
            method_status.append("fixed_call_or_time_cap")
        state = scanned_state
        calls.append(count)
    D = np.zeros_like(cross)
    D[active] = projector_to_D @ best_Z
    return D, {"proposal_axes": int(retained.sum()), "smoothed_calls": calls, "status": method_status}


def analyze_moment(K, cross, K_bounds, cross_bounds, strata, quotas, ridge, archived_hash, *, deadline):
    """Solve and enclose one fixed target moment without returning a fitted vector or roster."""
    demand(K.dtype == cross.dtype == np.float64 and K.ndim == cross.ndim == 2 and
           K.shape == (len(cross), len(cross)) and len(cross) == len(strata) and cross.shape[1] > 0 and
           0 < ridge <= 1 and 0 <= archived_hash <= 1, "moment-admission")
    K_rad = np.max(radius_at(K_bounds, K), axis=1)
    B_rad = radius_at(cross_bounds, cross)
    demand(np.isfinite(K_rad).all() and np.isfinite(B_rad).all(), "finite-condensed-error-radii")
    groups = ordered_groups(strata, quotas)
    start = uniform_trial(K, cross, groups, ridge)
    whole = np.linalg.solve(K + ridge * np.eye(len(K)), cross)
    proposal, stop = optimized_trial(K, cross, groups, ridge, start, deadline)
    all_fibers = ((np.arange(len(K), dtype=np.intp), len(K)),)
    intervals = {
        "zero_trial_separable": enclosed_trial(K, cross, K_rad, B_rad, np.zeros_like(cross), groups, ridge),
        "uniform_fractional_trial": enclosed_trial(K, cross, K_rad, B_rad, start, groups, ridge),
        "smoothed_trial": enclosed_trial(K, cross, K_rad, B_rad, proposal, groups, ridge),
        "all_candidate_trial": enclosed_trial(K, cross, K_rad, B_rad, whole, all_fibers, ridge),
    }
    label, upper_bound = min(((name, item[1]) for name, item in intervals.items()), key=lambda pair: pair[1])
    lower_bound = uniform_fractional_lower(K, cross, K_rad, B_rad, start, groups, ridge)
    demand(lower_bound <= upper_bound, "verified-fractional-lower-upper-order")
    # Report separation to the pinned historical scalar. The exact ideal comparator is not reconstructed.
    relative = float(upper(upper_bound - archived_hash))
    needed_hash_floor = float(upper(upper_bound - lower(TARGET)))
    return {
        "target_directions": cross.shape[1], "trial_intervals": intervals,
        "smallest_outward_upper": upper_bound, "binding_trial": label,
        "fractional_uniform_lower": lower_bound,
        "fractional_lower_already_reaches_reported_hash_plus_002":
            bool(lower_bound >= upper(archived_hash + upper(TARGET))),
        "fractional_optimum_enclosure_width": float(upper(upper_bound - lower_bound)),
        "max_candidate_gram_radius": float(np.max(K_rad)),
        "max_target_cross_radius": float(np.max(B_rad)),
        "archived_reported_hash_scalar": archived_hash,
        "upper_minus_archived_reported_hash": relative,
        "numerical_archived_scalar_comparison_below_002": bool(relative < lower(TARGET)),
        "would_exclude_ideal_gain_if_hash_lower_strictly_exceeds": needed_hash_floor,
        "unconditional_ideal_gain_exclusion_using_nonnegative_hash": bool(upper_bound < lower(TARGET)),
        "cutoff_requires_certified_ideal_hash_lower": True,
        "proposal_only_optimizer": stop,
    }
