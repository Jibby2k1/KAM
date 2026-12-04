"""Certify L1 mass-profile matching by a convex mixture of registered candidates."""

from fractions import Fraction
import math
from numbers import Real

import numpy as np


COVERAGE = Fraction(1, 5)
THRESHOLD_BUFFER = Fraction(1, 100_000_000)
MAX_RELATIVE_GAP = Fraction(1, 10_000_000)


def profile_array(values, name, ndim):
    """Admit real finite profiles, interpreted as their represented binary64 values."""
    try:
        items = np.asarray(values, dtype=object)
        if items.ndim != ndim or not items.size or any(
                not isinstance(x, Real) or isinstance(x, (bool, np.bool_)) for x in items.flat):
            raise ValueError
        result = np.asarray(items, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a nonempty numeric array with {ndim} dimensions") from error
    if not np.isfinite(result).all() or (result < 0).any():
        raise ValueError(f"{name} must contain finite nonnegative profiles")
    return result


def tolerance_value(value):
    try:
        converted = float(value) if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) else math.nan
    except (ValueError, OverflowError) as error:
        raise ValueError("residual_tolerance must be finite and positive") from error
    if not math.isfinite(converted) or converted <= 0:
        raise ValueError("residual_tolerance must be finite and positive")
    return converted


def outward(value, *, upper):
    """Return an outward binary64 bound, or None if it exceeds binary64's range."""
    try:
        number = float(value)
    except OverflowError:
        return None
    if not math.isfinite(number):
        return None
    exact = Fraction.from_float(number)
    if (upper and exact < value) or (not upper and exact > value):
        number = math.nextafter(number, math.inf if upper else -math.inf)
    return number if math.isfinite(number) else None


def checked_solution(solution, scaled, tolerance):
    """Validate solver residuals before deriving independently checkable witnesses."""
    candidates, dimension = scaled.shape
    if not solution.success or solution.status != 0:
        raise RuntimeError(f"HiGHS failed the mass-mixture linear program (status {solution.status})")
    point = np.asarray(solution.x, dtype=np.float64)
    marginals = np.asarray(solution.ineqlin.marginals, dtype=np.float64)
    if (point.shape != (candidates + dimension,) or marginals.shape != (2 * dimension,)
            or not np.isfinite(point).all() or not np.isfinite(marginals).all() or not math.isfinite(solution.fun)):
        raise RuntimeError("HiGHS returned an invalid primal or dual point")
    weights, slacks = point[:candidates], point[candidates:]
    residual = np.abs(weights @ scaled)
    if ((weights < -tolerance).any() or (weights > 1 + tolerance).any()
            or abs(math.fsum(weights) - 1) > tolerance or (slacks < -tolerance).any()
            or (residual - slacks > tolerance).any()
            or not math.isclose(solution.fun, math.fsum(slacks), rel_tol=tolerance, abs_tol=tolerance)):
        raise RuntimeError("HiGHS violated verified simplex or primal residual constraints")
    positive, negative = (-part for part in np.split(marginals, 2))
    if ((positive < -tolerance).any() or (negative < -tolerance).any()
            or (positive + negative > 1 + tolerance).any()):
        raise RuntimeError("HiGHS returned invalid L1 inequality multipliers")
    return np.maximum(weights, 0).tolist(), np.clip(positive - negative, -1, 1).tolist()


def highs_witnesses(deltas, tolerance):
    """Use HiGHS dual simplex to propose primal weights and an L1 dual witness."""
    try:
        from scipy.optimize import linprog
        from scipy.sparse import csr_matrix, eye, hstack, vstack
    except ImportError:
        return None

    candidates, dimension = deltas.shape
    # Scaling changes neither optimal weights nor the bounded dual vector.
    scaled = deltas / np.max(np.abs(deltas))
    transposed = csr_matrix(scaled.T)
    slack = -eye(dimension, format="csr")
    inequalities = vstack([hstack([transposed, slack]), hstack([-transposed, slack])], format="csr")
    equality = np.r_[np.ones(candidates), np.zeros(dimension)][None, :]
    cost = np.r_[np.zeros(candidates), np.ones(dimension)]
    solution = linprog(cost, A_ub=inequalities, b_ub=np.zeros(2 * dimension), A_eq=equality, b_eq=[1.],
                       bounds=(0., None), method="highs-ds",
                       options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    return checked_solution(solution, scaled, tolerance)


def exact_witnesses(weights_basis, witness, deltas):
    """Evaluate primal and dual certificates exactly on represented input words."""
    basis = [Fraction.from_float(x) for x in weights_basis]
    dual = [Fraction.from_float(x) for x in witness]
    if not basis or any(x < 0 for x in basis) or sum(basis) <= 0 or any(abs(x) > 1 for x in dual):
        raise RuntimeError("a feasible simplex point and bounded dual witness are required")
    denominator = sum(basis)
    weights = [x / denominator for x in basis]
    dimension = len(dual)
    active = [(weight, candidate) for weight, candidate in zip(weights, deltas, strict=True) if weight]
    primal = sum(abs(sum(weight * candidate[j] for weight, candidate in active))
                 for j in range(dimension)) / dimension
    lower = max(Fraction(0), min(sum(x * y for x, y in zip(dual, candidate, strict=True)) / dimension
                                 for candidate in deltas))
    if lower > primal:
        raise RuntimeError("the certified dual lower bound exceeded a feasible primal value")
    return weights, primal, lower


def coverage_status(primal, lower, target_mean):
    if (primal - lower) / target_mean > MAX_RELATIVE_GAP:
        return "unresolved"
    if primal / target_mean < COVERAGE - THRESHOLD_BUFFER:
        return "covered"
    if lower / target_mean > COVERAGE + THRESHOLD_BUFFER:
        return "excluded"
    return "unresolved"


def float64_recompute(weights, witness, deltas):
    """Recompute both witness objectives in float64 for separate diagnostics."""
    scale = np.max(np.abs(deltas))
    if scale == 0:
        return 0., 0.
    scaled = deltas / scale
    primal = min(1., float(np.mean(np.abs(np.asarray(weights) @ scaled)))) * scale
    lower = float(np.clip(np.min(scaled @ (np.asarray(witness) / scaled.shape[1])), 0, 1)) * scale
    return float(primal), float(lower)


def solve_mass_mixture(candidates, target, *, residual_tolerance=1e-8):
    """Return JSON-safe primal and dual results for the fixed 20% mean L1 cutoff.

    Candidate index 0 is the nearest registered candidate. Float inputs are
    interpreted as binary64 values, and weights are represented exactly by
    normalizing the returned weight_basis words. Primal, lower, and gap
    bounds are evaluated on exact rational values before outward conversion.
    If SciPy is unavailable, retain the best-single primal witness and a
    valid dual witness, which may leave fractional coverage unresolved.
    A None relative bound indicates that it exceeds the binary64 range.
    """
    tolerance = tolerance_value(residual_tolerance)
    matrix = profile_array(candidates, "candidates", 2)
    evidence = profile_array(target, "target", 1)
    count, dimension = matrix.shape
    if evidence.size != dimension:
        raise ValueError("candidate and target profiles must have the same dimension")
    exact_target = [Fraction.from_float(x) for x in evidence.tolist()]
    target_mean = sum(exact_target) / dimension
    if target_mean <= 0:
        raise ValueError("target mean must be positive")
    binary64_deltas = matrix - evidence
    deltas = [[Fraction.from_float(x) - y for x, y in zip(row, exact_target, strict=True)]
              for row in matrix.tolist()]
    single_errors = [sum(abs(x) for x in row) / dimension for row in deltas]
    best = min(range(count), key=single_errors.__getitem__)
    single_basis = [float(i == best) for i in range(count)]
    sign_witness = [float((x > 0) - (x < 0)) for x in deltas[best]]
    if count == 1 or single_errors[best] == 0:
        basis, witness, solver = single_basis, sign_witness, "exact-single-certificate"
    else:
        proposals = highs_witnesses(binary64_deltas, tolerance)
        if proposals is None:
            basis, witness, solver = single_basis, sign_witness, "single-fallback-scipy-unavailable"
        else:
            basis, witness = proposals
            solver = "scipy-highs-ds"
    weights, primal, lower = exact_witnesses(basis, witness, deltas)
    if primal > single_errors[best]:
        # Always report the stronger feasible upper bound. The same dual
        # witness remains valid for every choice of simplex weights.
        basis = single_basis
        weights, primal, lower = exact_witnesses(basis, witness, deltas)
    gap, cutoff = primal - lower, target_mean * COVERAGE
    status = coverage_status(primal, lower, target_mean)
    float_primal, float_lower = float64_recompute([float(x) for x in weights], witness, binary64_deltas)

    return {
        "solver": solver,
        "target_mean": outward(target_mean, upper=True),
        "coverage_fraction": float(COVERAGE),
        "coverage_buffer": float(THRESHOLD_BUFFER),
        "maximum_relative_gap": float(MAX_RELATIVE_GAP),
        "gap_within_tolerance": gap <= MAX_RELATIVE_GAP * target_mean,
        "coverage_status": status,
        "nearest_absolute_error": outward(single_errors[0], upper=True),
        "nearest_relative_error": outward(single_errors[0] / target_mean, upper=True),
        "nearest_covered": single_errors[0] <= cutoff,
        "best_single_index": best,
        "best_single_absolute_error": outward(single_errors[best], upper=True),
        "best_single_relative_error": outward(single_errors[best] / target_mean, upper=True),
        "best_single_covered": single_errors[best] <= cutoff,
        "primal_upper_bound": outward(primal, upper=True),
        "primal_relative_upper_bound": outward(primal / target_mean, upper=True),
        "dual_lower_bound": outward(lower, upper=False),
        "dual_relative_lower_bound": outward(lower / target_mean, upper=False),
        "certified_gap": outward(gap, upper=True),
        "certified_relative_gap": outward(gap / target_mean, upper=True),
        "float64_primal_recompute": float_primal,
        "float64_dual_recompute": float_lower,
        "weights": [float(x) for x in weights],
        "weight_basis": basis,
        "dual_witness": witness,
    }
