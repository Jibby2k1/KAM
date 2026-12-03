"""Forward-KL moment projection on one finite, fixed prepared-key bank."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import reduce

import numpy as np


RANK_MULTIPLIER = 64.0
INPUT_SUM_TOL = 4e-13
PROJECTED_TOL = 1e-12
ORIGINAL_SCALED_TOL = 8e-12
AFFINE_SCALED_TOL = 8e-12
MAX_STEPS = 100
MAX_LINE_STEPS = 32
MAX_LOGIT_STEP = 48.0
ARMIJO = 1e-4
DAMPING_LEVELS = (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)


class ProjectionError(ValueError):
    """Rejected row with a machine-readable reason and optional diagnostics."""

    def __init__(self, reason: str, diagnostics: dict | None = None):
        self.reason = reason
        self.diagnostics = {} if diagnostics is None else diagnostics
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    r: np.ndarray
    log_r: np.ndarray
    native_kl: float
    moment_residual: np.ndarray
    projected_moment_residual: np.ndarray
    value_difference: np.ndarray
    score_residual: np.ndarray
    affine_value_difference: np.ndarray
    teacher_read: np.ndarray
    fit_read: np.ndarray
    value_residual: np.ndarray
    diagnostics: dict


def _max_abs(array: np.ndarray) -> float:
    return float(np.max(np.abs(array), initial=0.0))


def _vector_sum(array: np.ndarray) -> float:
    return math.fsum(map(float, array))


def _validate(array: np.ndarray, name: str, ndim: int) -> None:
    if not isinstance(array, np.ndarray) or array.dtype != np.dtype(np.float64) or array.ndim != ndim:
        raise ProjectionError(f"{name}-requires-float64-array")
    if not np.isfinite(array).all():
        raise ProjectionError(f"{name}-nonfinite")


def _relative_centered(array: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore"):
        relative = array - array[0]
    if not np.isfinite(relative).all():
        raise ProjectionError(f"{name}-relative-range")
    span = np.max(np.abs(relative), axis=0)
    scale = np.where(span == 0.0, 1.0, span)
    scaled = relative / scale
    return scaled - np.mean(scaled, axis=0), scale


def _exact_orthogonal_columns(keys: np.ndarray, ceiling: int) -> list[list[int]]:
    """An exact orthogonal basis from centered binary64 columns via dyadic integers."""
    if ceiling == 0:
        return []
    n = keys.shape[0]

    def primitive(column: list[int]) -> list[int]:
        divisor = reduce(math.gcd, column, 0)
        return column if divisor <= 1 else [x // divisor for x in column]

    directions: list[list[int]] = []
    squared_norms: list[int] = []
    for column in keys.T:
        ratios = [float(value).as_integer_ratio() for value in column]
        depths = [den.bit_length() - 1 for _, den in ratios]
        depth = max(depths)
        integers = [num << (depth - d) for (num, _), d in zip(ratios, depths, strict=True)]
        center = sum(integers)
        current = primitive([n * entry - center for entry in integers])
        for previous, square in zip(directions, squared_norms, strict=True):
            cross = sum(x * y for x, y in zip(current, previous, strict=True))
            if cross:
                divisor = math.gcd(square, cross)
                a, b = square // divisor, cross // divisor
                current = primitive([a*x - b*y for x, y in zip(current, previous, strict=True)])
        if any(current):
            directions.append(current)
            squared_norms.append(sum(x*x for x in current))
            if len(directions) == ceiling:
                break
    return directions


def _round_exact_columns(columns: list[list[int]], n: int) -> np.ndarray:
    basis = np.empty((n, len(columns)), dtype=np.float64)
    for index, column in enumerate(columns):
        maximum = max(column, key=abs)
        scaled = np.array([entry / maximum for entry in column], dtype=np.float64)
        basis[:, index] = scaled * (math.sqrt(n) / np.linalg.norm(scaled))
    return basis


def _basis(keys: np.ndarray, normalized_keys: np.ndarray) -> tuple[np.ndarray, dict]:
    n, d = keys.shape
    ceiling = min(n - 1, d)
    try:
        left, singular, _ = np.linalg.svd(normalized_keys, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ProjectionError("key-svd-failed") from exc
    cutoff = RANK_MULTIPLIER * np.finfo(np.float64).eps * max(n, d) * float(singular.max(initial=0.0))
    rank = min(ceiling, int(np.count_nonzero(singular > cutoff)))
    stats = {
        "rank": rank,
        "rank_ceiling": ceiling,
        "rank_cutoff_scaled": float(cutoff),
        "scaled_centered_key_singular_values": singular.tolist(),
        "rank_certificate": "scaled-svd-full-ceiling",
        "exact_binary64_affine_rank_if_computed": None,
    }
    fragile = rank > 0 and singular[rank - 1] < 1e-4 * singular[0]
    if rank < ceiling or fragile:
        exact_columns = _exact_orthogonal_columns(keys, ceiling)
        exact = len(exact_columns)
        stats["rank_certificate"] = "exact-dyadic-affine-rank"
        stats["exact_binary64_affine_rank_if_computed"] = exact
        stats["basis_construction"] = "exact-centered-dyadic-orthogonal-directions"
        if exact != rank:
            raise ProjectionError("key-rank-unresolved-at-binary64-cutoff", stats)
        basis = _round_exact_columns(exact_columns, n)
    elif rank == 0:
        basis = np.empty((n, 0), dtype=np.float64)
        stats["basis_construction"] = "empty"
    else:
        chosen = left[:, :rank]
        try:
            orthonormal, _ = np.linalg.qr(chosen - np.mean(chosen, axis=0), mode="reduced")
        except np.linalg.LinAlgError as exc:
            raise ProjectionError("key-qr-failed", stats) from exc
        # The sign convention removes sign flips at rows with a unique maximal entry.
        pivots = np.argmax(np.abs(orthonormal), axis=0)
        signs = np.where(orthonormal[pivots, np.arange(rank)] < 0.0, -1.0, 1.0)
        basis = orthonormal * signs * math.sqrt(n)
        stats["basis_construction"] = "scaled-svd-then-recentered-qr"
    orthogonality = _max_abs(basis.T @ basis / n - np.eye(rank))
    center = _max_abs(np.mean(basis, axis=0))
    synthesis = _max_abs(normalized_keys - basis @ (basis.T @ normalized_keys / n))
    stats.update(basis_gram_error=orthogonality, basis_mean_error=center, scaled_key_synthesis_error=synthesis)
    if max(orthogonality, center, synthesis) > 8e-12:
        raise ProjectionError("key-basis-audit", stats)
    return basis, stats


def _softmax(logit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        shifted = logit - np.max(logit)
        exp = np.exp(shifted)
    if not np.isfinite(shifted).all():
        raise ProjectionError("nonfinite-logit-span")
    total = _vector_sum(exp)
    return exp / total, shifted - math.log(total)


def _expm1_minus_identity(value: np.ndarray) -> np.ndarray:
    result = np.empty_like(value)
    small = np.abs(value) < 0.015625
    x = value[small]
    result[small] = x * x * (
        0.5 + x * (1.0 / 6 + x * (1.0 / 24 + x * (1.0 / 120 + x * (1.0 / 720 + x / 5040))))
    )
    result[~small] = np.expm1(value[~small]) - value[~small]
    return result


def _native_kl(p: np.ndarray, r: np.ndarray) -> float:
    # Generalized per-token KL is nonnegative and cancels common mass analytically.
    # Using log1p for nearby returned probabilities preserves tiny disagreements.
    delta = r - p
    nearby = np.abs(delta) <= 0.5 * p
    ratio_log = np.empty_like(p)
    ratio_log[nearby] = np.log1p(delta[nearby] / p[nearby])
    ratio_log[~nearby] = np.log(r[~nearby]) - np.log(p[~nearby])
    large = ratio_log > 40.0
    terms = np.empty_like(p)
    terms[large] = delta[large] - p[large] * ratio_log[large]
    terms[~large] = p[~large] * _expm1_minus_identity(ratio_log[~large])
    return _vector_sum(terms)


def _solve(
    p: np.ndarray, base: np.ndarray, basis: np.ndarray, normalized_keys: np.ndarray, teacher: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict]:
    n, rank = basis.shape
    parameter = np.zeros(rank, dtype=np.float64)
    r, log_r = _softmax(base)
    initial = "base"
    if rank:
        least_squares = basis.T @ (teacher / n)
        with np.errstate(over="ignore", invalid="ignore"):
            trial_logit = base + basis @ least_squares
        if np.isfinite(trial_logit).all():
            try:
                trial, trial_log = _softmax(trial_logit)
            except ProjectionError:
                pass
            else:
                improvement = _vector_sum(p * (trial_log - log_r))
                if improvement > 0.0:
                    parameter, r, log_r = least_squares, trial, trial_log
                    initial = "teacher-log-score-projection"
    step_count = 0
    trials = 0
    damped = 0
    eye = np.eye(rank)
    while True:
        error = r - p
        gradient = error @ basis
        proj_error = _max_abs(gradient)
        native_scaled_error = _max_abs(error @ normalized_keys)
        if proj_error <= PROJECTED_TOL and native_scaled_error <= ORIGINAL_SCALED_TOL:
            break
        stats = {
            "iterations": step_count, "line_search_trials": trials,
            "projected_residual_linf": proj_error, "original_scaled_residual_linf": native_scaled_error,
        }
        if step_count >= MAX_STEPS:
            raise ProjectionError("moment-convergence-step-cap", stats)
        centered = basis - r @ basis
        hessian = centered.T @ (r[:, None] * centered)
        hessian_scale = max(float(np.max(np.diag(hessian), initial=0.0)), 1e-16)
        accepted = False
        for damping in DAMPING_LEVELS:
            try:
                direction = np.linalg.solve(hessian + damping * hessian_scale * eye, gradient)
            except np.linalg.LinAlgError:
                continue
            dose = basis @ direction
            if not np.isfinite(dose).all() or not np.isfinite(direction).all():
                continue
            norm = _max_abs(dose)
            decrease = float(gradient @ direction)
            if not decrease > 0.0 or not norm > 0.0 or not math.isfinite(decrease):
                continue
            amount = min(1.0, MAX_LOGIT_STEP / norm)
            for _ in range(MAX_LINE_STEPS):
                change = -amount * dose
                centered_change = change - float(r @ change)
                # This evaluates the exact dual change analytically while avoiding
                # subtraction of nearly equal objective values near convergence.
                excess = _vector_sum(r * _expm1_minus_identity(centered_change))
                objective_change = float(error @ change) + math.log1p(excess)
                trials += 1
                if objective_change <= -(ARMIJO * amount) * decrease:
                    parameter = parameter - amount * direction
                    r, log_r = _softmax(base + basis @ parameter)
                    damped += int(damping > 0.0)
                    accepted = True
                    break
                amount *= 0.5
            if accepted:
                break
        if not accepted:
            raise ProjectionError("moment-line-search-stalled", stats)
        step_count += 1
    checks = {
        "initialization": initial, "iterations": step_count, "line_search_trials": trials,
        "damped_steps": damped, "projected_residual_linf": proj_error,
        "original_scaled_residual_linf": native_scaled_error,
    }
    if rank:
        centered = basis - r @ basis
        try:
            eigenvalues = np.linalg.eigvalsh(centered.T @ (r[:, None] * centered))
        except np.linalg.LinAlgError as exc:
            raise ProjectionError("fitted-hessian-diagnostic", checks) from exc
        checks["fitted_hessian_eigenvalues"] = eigenvalues.tolist()
    else:
        checks["fitted_hessian_eigenvalues"] = []
    return r, log_r, checks


def fit_fixed_keys(
    keys: np.ndarray,
    p: np.ndarray,
    values: np.ndarray,
    *,
    base_log_weights: np.ndarray | None = None,
) -> ProjectionResult:
    """Fit p by softmax(base_log_weights + prepared_keys @ unrestricted_weights)."""
    _validate(keys, "keys", 2)
    _validate(p, "source-probabilities", 1)
    _validate(values, "values", 2)
    n = keys.shape[0]
    if n == 0 or p.shape != (n,) or values.shape[0] != n:
        raise ProjectionError("row-shape")
    if not (p > 0.0).all():
        raise ProjectionError("source-probabilities-not-positive")
    p_max = float(np.max(p))
    if p_max > 1.0 + INPUT_SUM_TOL:
        raise ProjectionError("source-probabilities-not-normalized")
    input_mass = _vector_sum(p)
    if abs(input_mass - 1.0) > INPUT_SUM_TOL:
        raise ProjectionError("source-probabilities-not-normalized")
    p = p / input_mass

    if base_log_weights is None:
        base = np.zeros(n, dtype=np.float64)
    else:
        _validate(base_log_weights, "base-log-weights", 1)
        if base_log_weights.shape != (n,):
            raise ProjectionError("base-log-weights-shape")
        with np.errstate(over="ignore"):
            base = base_log_weights - np.max(base_log_weights)
        if not np.isfinite(base).all():
            raise ProjectionError("base-log-weights-range")

    normalized_keys, key_scale = _relative_centered(keys, "keys")
    scaled_values, value_scale = _relative_centered(values, "values")
    basis, rank_checks = _basis(keys, normalized_keys)
    teacher = np.log(p) - base
    teacher -= _vector_sum(teacher / n)
    if not np.isfinite(teacher).all():
        raise ProjectionError("teacher-log-score-range", rank_checks)
    r, log_r, solve_checks = _solve(p, base, basis, normalized_keys, teacher)
    checks = {**rank_checks, **solve_checks}
    if not (r > 0.0).all():
        raise ProjectionError("fitted-probabilities-not-positive", checks)
    probability_mass_error = abs(_vector_sum(r) - 1.0)
    if probability_mass_error > INPUT_SUM_TOL:
        raise ProjectionError("fitted-probabilities-not-normalized", checks)

    def projected(score: np.ndarray) -> np.ndarray:
        return basis @ (basis.T @ (score / n))

    log_score_residual = teacher - projected(teacher)
    normalized_affine = projected(scaled_values)
    normalized_residual = scaled_values - normalized_affine
    difference = p - r
    with np.errstate(over="ignore", invalid="ignore"):
        centered_moment = (difference @ normalized_keys) * key_scale
        raw_moments = p @ keys - r @ keys
    raw_key_scale = np.max(np.abs(keys), axis=0)
    raw_key_scale = np.where(raw_key_scale == 0.0, 1.0, raw_key_scale)
    raw_scaled_error = _max_abs(raw_moments / raw_key_scale)
    affine_value_delta_scaled = difference @ normalized_affine
    value_delta_scaled = difference @ scaled_values
    residual_delta_scaled = difference @ normalized_residual
    affine_error = _max_abs(affine_value_delta_scaled)
    read_decomposition_error = _max_abs(value_delta_scaled - affine_value_delta_scaled - residual_delta_scaled)
    checks.update(
        n=n, key_columns=keys.shape[1], value_columns=values.shape[1],
        used_base_log_weights=base_log_weights is not None,
        source_probability_mass_error=abs(input_mass - 1.0), fit_probability_mass_error=probability_mass_error,
        source_min_probability=float(np.min(p)), fit_min_probability=float(np.min(r)),
        log_r_reconstruction_linf=_max_abs(log_r - np.log(r)),
        original_direct_moment_residual_linf=_max_abs(raw_moments),
        original_direct_scaled_moment_residual_linf=raw_scaled_error,
        raw_centered_moment_residual_linf=_max_abs(centered_moment),
        affine_value_residual_linf_scaled=affine_error,
        value_decomposition_rounding_linf_scaled=read_decomposition_error,
        score_residual_linf=_max_abs(log_score_residual),
    )
    if not math.isfinite(raw_scaled_error) or raw_scaled_error > ORIGINAL_SCALED_TOL:
        raise ProjectionError("original-direct-moment-audit", checks)
    if max(affine_error, read_decomposition_error) > AFFINE_SCALED_TOL:
        raise ProjectionError("affine-value-null-audit", checks)
    native_kl = _native_kl(p, r)
    with np.errstate(over="ignore", invalid="ignore"):
        p_read = p @ values
        r_read = r @ values
        value_delta = value_delta_scaled * value_scale
        value_residual = normalized_residual * value_scale
        affine_value_delta = affine_value_delta_scaled * value_scale
    arrays = (raw_moments, difference @ basis, value_delta, log_score_residual,
              affine_value_delta, p_read, r_read, value_residual)
    if not (math.isfinite(native_kl) and native_kl >= 0.0 and all(np.isfinite(x).all() for x in arrays)):
        raise ProjectionError("nonfinite-final-diagnostics", checks)
    return ProjectionResult(r, log_r, native_kl, *arrays, checks)
