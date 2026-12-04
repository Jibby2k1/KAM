"""Verify numerical mass-mixture decisions on generated profiles only."""

from fractions import Fraction
import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import mass_mixture as mixture


def reject(operation, message, kind=ValueError):
    try:
        operation()
    except kind as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("an invalid mass mixture was admitted")


def verify_certificate(result, candidates, target):
    delta = [[Fraction(float(x)) - Fraction(float(y)) for x, y in zip(row, target, strict=True)]
             for row in candidates]
    basis = [Fraction(x) for x in result["weight_basis"]]
    weights = [x / sum(basis) for x in basis]
    witness = [Fraction(x) for x in result["dual_witness"]]
    dimension = len(target)
    assert sum(weights) == 1 and min(weights) >= 0 and max(map(abs, witness)) <= 1
    exact_primal = sum(abs(sum(w * d[j] for w, d in zip(weights, delta, strict=True)))
                       for j in range(dimension)) / dimension
    exact_lower = max(Fraction(0), min(sum(s * x for s, x in zip(witness, row, strict=True)) / dimension
                                       for row in delta))
    assert Fraction(result["dual_lower_bound"]) <= exact_lower <= exact_primal <= Fraction(result["primal_upper_bound"])
    assert Fraction(result["certified_gap"]) >= exact_primal - exact_lower
    assert math.isclose(result["float64_primal_recompute"], float(exact_primal), abs_tol=1e-14)
    assert math.isclose(result["float64_dual_recompute"], float(exact_lower), abs_tol=1e-14)
    json.dumps(result, allow_nan=False)


def known_profiles():
    inside = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]
    interior_target = [.5, .5]
    fit = mixture.solve_mass_mixture(inside, interior_target)
    assert fit["coverage_status"] == "covered" and fit["gap_within_tolerance"]
    assert not fit["nearest_covered"] and not fit["best_single_covered"]
    assert fit["primal_upper_bound"] == fit["certified_gap"] == 0
    assert fit == mixture.solve_mass_mixture(inside, interior_target)
    verify_certificate(fit, inside, interior_target)

    outside = [[0., 1.], [1., 0.]]
    exterior_target = [.75, .75]
    miss = mixture.solve_mass_mixture(outside, exterior_target)
    assert miss["coverage_status"] == "excluded" and miss["gap_within_tolerance"]
    assert miss["dual_witness"] == [-1., -1.] and miss["dual_lower_bound"] == miss["primal_upper_bound"] == .25
    assert miss["dual_relative_lower_bound"] < 1 / 3 + math.ulp(1 / 3) <= miss["primal_relative_upper_bound"]
    verify_certificate(miss, outside, exterior_target)

    near = [[.25, .50], [.25, .75]]
    near_target = [.375, .625]
    shell = mixture.solve_mass_mixture(near, near_target)
    assert shell["coverage_status"] == "covered" and not shell["best_single_covered"]
    assert shell["primal_relative_upper_bound"] == .125 and shell["dual_relative_lower_bound"] == .125
    verify_certificate(shell, near, near_target)

    nearest, e = [[0.], [.51], [1.]], [.5]
    best_not_nearest = mixture.solve_mass_mixture(nearest, e)
    assert best_not_nearest["best_single_index"] == 1
    assert not best_not_nearest["nearest_covered"] and best_not_nearest["best_single_covered"]
    verify_certificate(best_not_nearest, nearest, e)

    single = mixture.solve_mass_mixture([[4.]], [5.])
    assert single["nearest_covered"] and single["best_single_covered"]
    assert single["coverage_status"] == "unresolved"
    tiny = math.ulp(0.)
    huge_ratio = mixture.solve_mass_mixture([[1.]], [tiny])
    assert huge_ratio["coverage_status"] == "excluded" and huge_ratio["certified_relative_gap"] == 0
    assert huge_ratio["primal_relative_upper_bound"] is None
    verify_certificate(huge_ratio, [[1.]], [tiny])


def frozen_gates():
    one = Fraction(1)
    buffer, gap = mixture.THRESHOLD_BUFFER, mixture.MAX_RELATIVE_GAP
    low, high = mixture.COVERAGE - buffer, mixture.COVERAGE + buffer
    close = buffer / 2
    for value in (low, mixture.COVERAGE, high):
        assert mixture.coverage_status(value, value, one) == "unresolved"
    assert mixture.coverage_status(low - close, low - close, one) == "covered"
    assert mixture.coverage_status(high + close, high + close, one) == "excluded"
    lower = Fraction(1, 10)
    assert mixture.coverage_status(lower + gap, lower, one) == "covered"
    assert mixture.coverage_status(lower + gap + close, lower, one) == "unresolved"

    candidates, evidence = [[0., 1.], [1., 0.]], [.5, .5]
    with patch.object(mixture, "highs_witnesses", return_value=None):
        fallback = mixture.solve_mass_mixture(candidates, evidence)
    assert fallback["solver"] == "single-fallback-scipy-unavailable"
    assert fallback["coverage_status"] == "unresolved" and not fallback["gap_within_tolerance"]
    verify_certificate(fallback, candidates, evidence)


def invalid_profiles():
    for candidates, e, message in (
        ([], [.1], "nonempty numeric"), ([.1], [.1], "2 dimensions"), ([[.1]], [[.1]], "1 dimensions"),
        ([[.1, .2], [.3]], [.1, .2], "nonempty numeric"), ([[.1]], [.1, .2], "same dimension"),
        ([[.1, .2]], [0., 0.], "target mean must be positive"), ([[-.1]], [.1], "finite nonnegative"),
        ([[.1]], [-.1], "finite nonnegative"), ([[math.inf]], [.1], "finite nonnegative"),
        ([[.1]], [math.nan], "finite nonnegative"), ([[".1"]], [.1], "nonempty numeric"),
        ([[True, .1]], [.1, .1], "nonempty numeric"), ([[1j]], [.1], "nonempty numeric"),
    ):
        reject(lambda: mixture.solve_mass_mixture(candidates, e), message)
    for tolerance in (0, -1, True, "0.01", math.nan, math.inf):
        reject(lambda: mixture.solve_mass_mixture([[.1]], [.2], residual_tolerance=tolerance), "finite and positive")


def invalid_solver_points():
    scaled = np.array([[-.25], [.75]])
    correct = {"success": True, "status": 0, "x": [0.75, .25, 0.], "fun": 0.,
               "ineqlin": SimpleNamespace(marginals=[0., 0.])}
    assert mixture.checked_solution(SimpleNamespace(**correct), scaled, 1e-8) == ([.75, .25], [0.])
    for updates, message in (({"success": False, "status": 4}, "failed"),
                             ({"x": [1., 0., 0.]}, "primal residual"),
                             ({"x": [1.01, -.01, .5]}, "simplex"),
                             ({"x": [math.nan, .25, 0.]}, "invalid primal or dual"),
                             ({"ineqlin": SimpleNamespace(marginals=[-1.1, 0.])}, "invalid L1")):
        solution = SimpleNamespace(**(correct | updates))
        reject(lambda: mixture.checked_solution(solution, scaled, 1e-8), message, RuntimeError)


if __name__ == "__main__":
    known_profiles()
    frozen_gates()
    invalid_profiles()
    invalid_solver_points()
    print("Generated mass-mixture interior, separating dual, ambiguity, and invalid inputs verified.")
