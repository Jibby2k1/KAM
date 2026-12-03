"""Constructive fixed-key pure-dot optimization for a prescribed value write."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec
import math
from pathlib import Path

import numpy as np

from radius_e704 import RadiusAudit, certify_local_radius

VALUE_ATOL = 1e-9
VALUE_RTOL = 1e-8
MAX_ITERATIONS = 80
MAX_BACKTRACKS = 24
MAX_SCORE_STEP = 8.0
MAX_SCORE_SPAN = 384.0
DAMPINGS = (0., 1e-12, 1e-9, 1e-6, 1e-3, 1.)
PROBABILITY_MASS_TOL = 4e-13
RANK_FACTOR = 64.
SCORE_SPAN_TOL = 2e-9
ESCAPE_DOSES = (1 / 64, 1 / 8, 1 / 2, 1.)
ESCAPE_LIMIT = 2
E697_NUMERIC_SHA256 = "a069c23837d170a08014e9a29edc19a15d744afe102115ed4103656714121487"


class ValueFitError(ValueError):
    """Ill-posed input or unresolved numerical fixed-score chart."""


@dataclass(frozen=True, slots=True)
class ValueFit:
    status: str
    converged: bool
    tolerance: float
    q: np.ndarray
    effective_query: np.ndarray
    start_query: np.ndarray
    target_write: np.ndarray
    achieved_write: np.ndarray
    baseline_write: np.ndarray
    residual: np.ndarray
    residual_linf: float
    residual_l2: float
    independent_direct_residual_linf: float
    baseline_residual_linf: float
    baseline_residual_l2: float
    head_write_dose_vs_r_l2: float
    probability_tv_vs_r: float
    probability_l2_vs_r: float
    probability_tv_vs_p: float
    native_forward_kl: float
    baseline_forward_kl: float
    post_ov_relative_error: float | None
    post_ov_error_l2: float | None
    post_ov_write_dose_vs_r_l2: float | None
    baseline_post_ov_relative_error: float | None
    baseline_post_ov_error_l2: float | None
    target_post_ov_l2: float | None
    chart_rank: int
    initial_cross_rank: int
    final_cross_rank: int
    positive_full_support: bool
    score_span_verified: bool
    score_span_reconstruction_linf: float
    start_log_score_reconstruction_linf: float
    evaluated_iterations: int
    accepted_steps: int
    stationary_escape_steps: int
    local_radius: RadiusAudit


@dataclass(frozen=True, slots=True)
class _Point:
    parameters: np.ndarray
    query: np.ndarray
    probabilities: np.ndarray
    residual: np.ndarray
    objective: float


def _array(x, ndim, label):
    if (type(x) is not np.ndarray or x.dtype != np.float64 or x.ndim != ndim
            or not x.size or not np.isfinite(x).all()):
        raise ValueFitError(f"{label}-requires-nonempty-finite-float64-array")


def _probabilities(x, n, label):
    _array(x, 1, label)
    if x.shape != (n,) or not bool((x > 0).all()):
        raise ValueFitError(f"{label}-requires-positive-full-support")
    mass = math.fsum(x)
    if abs(mass - 1) > PROBABILITY_MASS_TOL:
        raise ValueFitError(f"{label}-requires-unit-mass")
    return x / mass


def _relative(x, label):
    with np.errstate(over="ignore", invalid="ignore"):
        centered = x - x[0]
    if not np.isfinite(centered).all():
        raise ValueFitError(f"{label}-relative-overflow")
    return centered


def _rank(singular, dimensions):
    if not len(singular):
        return 0
    cutoff = RANK_FACTOR * np.finfo(np.float64).eps * max(dimensions) * singular[0]
    return int(np.count_nonzero(singular > cutoff))


def _chart(key_diff):
    """Greedy canonical pivots in scaled keys with an explicit raw query lift."""
    n, d = key_diff.shape
    scale = np.max(np.abs(key_diff), axis=0)
    scale = np.where(scale == 0, 1., scale)
    raw = key_diff / scale
    centered = raw - raw.mean(axis=0)
    host_singular = np.linalg.svd(centered, compute_uv=False)
    rank = min(_rank(host_singular, centered.shape), n - 1)
    remaining = list(range(d))
    residual = centered.copy()
    coefficients = np.eye(d)
    mapped = []
    for _ in range(rank):
        pivot = remaining[int(np.argmax(np.linalg.norm(residual[:, remaining], axis=0)))]
        remaining.remove(pivot)
        gain = np.linalg.norm(residual[:, pivot]) / math.sqrt(n)
        if not gain > 0:
            raise ValueFitError("key-affine-chart-degenerate")
        basis = residual[:, pivot] / gain
        direction = coefficients[:, pivot] / gain
        mapped.append(direction)
        for _ in range(2):
            inner = basis @ residual / n
            residual -= np.outer(basis, inner)
            coefficients -= np.outer(direction, inner)

    lift = (np.column_stack(mapped) / scale[:, None] if mapped else np.empty((d, 0)))
    features = key_diff @ lift
    centered_features = features - features.mean(axis=0)
    gram_error = float(np.max(np.abs(centered_features.T @ centered_features / n - np.eye(rank)), initial=0.))
    reconstruction = centered_features @ (centered_features.T @ centered / n)
    span_error = float(np.max(np.abs(reconstruction - centered), initial=0.))
    if not np.isfinite(features).all() or max(gram_error, span_error) > 2e-8:
        raise ValueFitError("key-affine-chart-reconstruction-unresolved")
    return lift, features, rank


def _softmax(logits):
    if not np.isfinite(logits).all():
        return None
    relative = logits - logits.max()
    if float(-relative.min()) > MAX_SCORE_SPAN:
        return None
    weights = np.exp(relative)
    return weights / math.fsum(weights)


def _magnitude(vector):
    return float(np.linalg.norm(vector))


def _linf(vector):
    return float(np.max(np.abs(vector), initial=0.))


def _evaluate(parameters, lift, key_diff, normalized_v, p):
    with np.errstate(over="ignore", invalid="ignore"):
        query = lift @ parameters
        q = _softmax(key_diff @ query)
    if q is None or not np.isfinite(query).all() or not bool((q > 0).all()):
        return None
    residual = (q - p) @ normalized_v
    return _Point(parameters, query, q, residual, 0.5 * float(residual @ residual))


def covariance(probabilities, values, keys):
    centered_v = values - probabilities @ values
    centered_k = keys - probabilities @ keys
    return centered_v.T @ (probabilities[:, None] * centered_k)


def _inverse_proposal(q, v, k):
    jacobian = covariance(q, v, k)
    u, s, vt = np.linalg.svd(jacobian, full_matrices=False)
    rank = _rank(s, jacobian.shape)
    if rank < v.shape[1]:
        return rank, None
    proposed = (vt.T / s) @ u.T
    return rank, proposed if np.isfinite(proposed).all() else None


def _damped_step(current, evaluate, jacobian, features):
    u, s, vt = np.linalg.svd(jacobian, full_matrices=False)
    if not len(s) or s[0] == 0:
        return None
    gradient = jacobian.T @ current.residual
    effective = _rank(s, jacobian.shape)
    target = u.T @ (-current.residual)
    for damping in DAMPINGS:
        inverse = np.zeros_like(s)
        if damping == 0:
            inverse[:effective] = 1. / s[:effective]
        else:
            ratio = s / s[0]
            inverse = (ratio / (ratio**2 + damping)) / s[0]
        direction = vt.T @ (inverse * target)
        change = _linf(features @ direction)
        if change > MAX_SCORE_STEP:
            direction = direction * (MAX_SCORE_STEP / change)
        descent = float(gradient @ direction)
        if not math.isfinite(descent) or descent >= 0:
            continue
        for j in range(MAX_BACKTRACKS):
            step = 2.0 ** -j
            new = evaluate(current.parameters + step * direction)
            if (new is not None and new.objective < current.objective
                    and new.objective <= current.objective + 1e-4 * step * descent):
                return new
    return None


def _coordinate_escape(current, evaluate):
    # This small fixed trust search is used only when the local Newton route stalls.
    best = current
    for dose in ESCAPE_DOSES:
        for j in range(len(current.parameters)):
            for sign in (-1., 1.):
                proposal = current.parameters.copy()
                proposal[j] += sign * dose
                new = evaluate(proposal)
                if new is not None and new.objective < best.objective:
                    best = new
    return best if best is not current else None


def _kl(p, q):
    # Positive generalized-KL terms avoid subtracting two nearly equal total masses.
    delta = q - p
    near = np.abs(delta) < 1e-3 * p
    d = delta[near] / p[near]
    terms = np.empty_like(p)
    terms[near] = p[near] * d**2 * (0.5 + d * (-1/3 + d * (1/4 + d * (-1/5 + d / 6))))
    terms[~near] = q[~near] - p[~near] - p[~near] * (np.log(q[~near]) - np.log(p[~near]))
    return math.fsum(terms)


def fit_value_write(keys, values, p, r=None, *, value_atol=VALUE_ATOL, value_rtol=VALUE_RTOL,
                    certify_radius=True, post_ov=None):
    """Fit an explicit same-key dot query to the actual value write.

    If r is absent, the owner may expose the pinned E697 project_e697 module.
    A supplied r must be the positive same-key forward-KL solution and is
    independently audited for both dot-score span and key stationarity.
    """
    _array(keys, 2, "keys")
    _array(values, 2, "values")
    n = len(keys)
    if len(values) != n:
        raise ValueFitError("mixed-bank-row-counts")
    supplied_p = p
    p = _probabilities(p, n, "native-p")
    if r is None:
        spec = find_spec("project_e697")
        if spec is None or spec.origin is None or not Path(spec.origin).is_file():
            raise ValueFitError("forward-kl-parent-source-missing")
        if sha256(Path(spec.origin).read_bytes()).hexdigest() != E697_NUMERIC_SHA256:
            raise ValueFitError("forward-kl-parent-source-sha-mismatch")
        from project_e697 import ProjectionError, fit_fixed_keys
        try:
            r = fit_fixed_keys(keys, p, values).r
        except ProjectionError as error:
            raise ValueFitError("forward-kl-parent-unresolved") from error
    r = _probabilities(r, n, "forward-kl-refit-r")
    if (not math.isfinite(value_atol) or not math.isfinite(value_rtol)
            or value_atol <= 0 or value_rtol < 0 or type(certify_radius) is not bool):
        raise ValueFitError("invalid-fixed-evaluation-settings")
    if post_ov is not None:
        _array(post_ov, 2, "post-ov")
        if post_ov.shape[1] != values.shape[1]:
            raise ValueFitError("post-ov-input-width")

    key_diff, value_diff = _relative(keys, "keys"), _relative(values, "values")
    lift, features, chart_rank = _chart(key_diff)
    value_unit = _linf(value_diff) or 1.
    normalized_v = value_diff / value_unit
    target_write = values[0] + p @ value_diff
    baseline_write = values[0] + r @ value_diff
    tolerance = value_atol + value_rtol * max(1., _linf(target_write))
    r_log = np.log(r) - math.log(r[0])
    params = (np.linalg.lstsq(features, r_log, rcond=None)[0] if chart_rank else np.empty((0,)))

    def evaluate(b):
        return _evaluate(b, lift, key_diff, normalized_v, p)

    start = evaluate(params)
    if start is None:
        raise ValueFitError("initial-dot-replay-outside-numeric-score-span")
    start_logits = key_diff @ start.query
    start_error = _linf(start_logits - r_log)
    if start_error > SCORE_SPAN_TOL * max(1., _linf(r_log)):
        raise ValueFitError("initial-probabilities-not-in-pure-dot-span")
    key_scales = np.max(np.abs(key_diff), axis=0)
    safe_scales = np.where(key_scales == 0, 1., key_scales)
    if (_linf((p - r) @ (key_diff / safe_scales)) > 8e-12
            or _linf((p - start.probabilities) @ (key_diff / safe_scales)) > 1e-10):
        raise ValueFitError("initial-probabilities-not-forward-kl-stationary")
    rank, proposed_inverse = _inverse_proposal(start.probabilities, value_diff, key_diff)
    radius = (certify_local_radius(keys, values, start.query, start.probabilities, supplied_p, proposed_inverse, rank)
              if certify_radius else RadiusAudit("disabled", rank))

    current = start
    iterations = accepted = escapes = 0
    status = "iteration-budget-unresolved"
    for _ in range(MAX_ITERATIONS + 1):
        if _linf(current.residual) * value_unit <= tolerance:
            status = "attained-numerically"
            break
        if iterations >= MAX_ITERATIONS:
            break
        if not chart_rank:
            status = "empty-affine-chart-unresolved"
            break
        iterations += 1
        jacobian = covariance(current.probabilities, normalized_v, features)
        moved = _damped_step(current, evaluate, jacobian, features)
        if moved is None and escapes < ESCAPE_LIMIT:
            moved = _coordinate_escape(current, evaluate)
            if moved is not None:
                escapes += 1
        if moved is None:
            status = "stationary-or-step-unresolved"
            break
        current = moved
        accepted += 1

    explicit_logits = np.sum(key_diff * current.query[None, :], axis=1)
    synthesized = features @ current.parameters
    span_error = max(_linf(explicit_logits - synthesized),
                     _linf(explicit_logits - key_diff @ current.query))
    span_passed = bool(np.isfinite(explicit_logits).all()
                       and span_error <= SCORE_SPAN_TOL * max(1., _linf(explicit_logits)))
    explicit_q = _softmax(explicit_logits)
    support_passed = explicit_q is not None and bool((explicit_q > 0).all())
    if not support_passed:
        explicit_q = current.probabilities
    residual = (explicit_q - p) @ value_diff
    achieved_write = values[0] + explicit_q @ value_diff
    direct_error = _linf(explicit_q @ values - p @ values)
    if not support_passed:
        status = "explicit-dot-positive-support-unresolved"
    elif not span_passed:
        status = "explicit-dot-reconstruction-unresolved"
    elif max(_linf(residual), direct_error) <= tolerance:
        status = "attained-numerically"
    elif status == "attained-numerically":
        status = "independent-write-recheck-unresolved"
    dose = (explicit_q - r) @ value_diff
    baseline_residual = (r - p) @ value_diff
    ov_error = ov_dose = ov_relative = baseline_ov = baseline_ov_relative = ov_norm = None
    if post_ov is not None:
        ov_error = _magnitude(post_ov @ residual)
        ov_dose = _magnitude(post_ov @ dose)
        baseline_ov = _magnitude(post_ov @ baseline_residual)
        ov_norm = _magnitude(post_ov @ target_write)
        if ov_norm:
            ov_relative = ov_error / ov_norm
            baseline_ov_relative = baseline_ov / ov_norm
    final_rank, _ = _inverse_proposal(explicit_q, value_diff, key_diff)
    return ValueFit(
        status=status, converged=status == "attained-numerically", tolerance=tolerance,
        q=explicit_q, effective_query=current.query, start_query=start.query,
        target_write=target_write, achieved_write=achieved_write, baseline_write=baseline_write,
        residual=residual, residual_linf=_linf(residual), residual_l2=_magnitude(residual),
        independent_direct_residual_linf=direct_error, baseline_residual_linf=_linf(baseline_residual),
        baseline_residual_l2=_magnitude(baseline_residual), head_write_dose_vs_r_l2=_magnitude(dose),
        probability_tv_vs_r=0.5 * math.fsum(np.abs(explicit_q - r)),
        probability_l2_vs_r=_magnitude(explicit_q - r),
        probability_tv_vs_p=0.5 * math.fsum(np.abs(explicit_q - p)),
        native_forward_kl=_kl(p, explicit_q), baseline_forward_kl=_kl(p, r),
        post_ov_relative_error=ov_relative, post_ov_error_l2=ov_error,
        post_ov_write_dose_vs_r_l2=ov_dose, baseline_post_ov_relative_error=baseline_ov_relative,
        baseline_post_ov_error_l2=baseline_ov, target_post_ov_l2=ov_norm, chart_rank=chart_rank,
        initial_cross_rank=rank, final_cross_rank=final_rank,
        positive_full_support=support_passed, score_span_verified=span_passed,
        score_span_reconstruction_linf=span_error, start_log_score_reconstruction_linf=start_error,
        evaluated_iterations=iterations, accepted_steps=accepted, stationary_escape_steps=escapes,
        local_radius=radius,
    )
