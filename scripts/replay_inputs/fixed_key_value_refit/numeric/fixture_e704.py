"""Independent generated checks for E704's numerical solver and exact brackets."""

import argparse
from decimal import Context, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from radius_e704 import _exp_negative_bounds, certify_local_radius, directed_float, sqrt_upper
from value_refit_e704 import ValueFitError, covariance, fit_value_write

PROJECT_E697_SHA = "a069c23837d170a08014e9a29edc19a15d744afe102115ed4103656714121487"
K = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
V = np.array([[1., 0.], [1., 0.], [0., 1.], [0., -1.]])


def pure_prob(keys, query):
    raw = [math.fsum(float(x * y) for x, y in zip(k, query, strict=True)) for k in keys]
    dense = [math.exp(logit - max(raw)) for logit in raw]
    total = math.fsum(dense)
    return np.array([a / total for a in dense])


def direct_write(p, values):
    return np.array([math.fsum(float(w * x) for w, x in zip(p, col, strict=True)) for col in values.T])


def verify_attained(fit, p, keys, values):
    assert fit.status == "attained-numerically" and fit.converged
    assert fit.positive_full_support and fit.score_span_verified
    independent = pure_prob(keys, fit.effective_query)
    assert np.all(independent > 0) and abs(math.fsum(independent) - 1.) < 1e-15
    np.testing.assert_allclose(fit.q, independent, atol=2e-15, rtol=2e-14)
    measured = float(max(abs(direct_write(independent, values) - direct_write(p, values))))
    assert measured <= fit.tolerance
    assert max(fit.residual_linf, fit.independent_direct_residual_linf) <= fit.tolerance
    assert fit.tolerance == 1e-9 + 1e-8 * max(1., max(abs(fit.target_write)))


def test_family():
    r = np.array([12., 3., 18., 2.]) / 35.
    invariant = np.array([1., 1., -1., -1.])
    ov = np.array([[1., 4.], [7., 2.], [1., 5.]])
    result = {}
    for name, epsilon, inside in (("local", 2.**-20, True), ("beyond_sufficient_radius", 2.**-8, False)):
        p = r + epsilon * invariant
        fit = fit_value_write(K, V, p, r, post_ov=ov)
        verify_attained(fit, p, K, V)
        assert fit.initial_cross_rank == fit.final_cross_rank == 2
        assert fit.baseline_residual_linf > fit.tolerance
        assert fit.head_write_dose_vs_r_l2 > 0 and fit.probability_tv_vs_r > 0
        assert fit.baseline_forward_kl < fit.native_forward_kl
        assert fit.local_radius.status == "outward-certified-e702-radius"
        assert fit.local_radius.certified_target_inside_local_ball is inside
        assert 0 < fit.local_radius.inverse_residual_upper < 1
        assert fit.post_ov_relative_error <= 2e-8
        assert abs(np.linalg.norm(ov @ (fit.achieved_write - fit.target_write)) - fit.post_ov_error_l2) < 2e-15
        np.testing.assert_allclose(fit.baseline_post_ov_error_l2,
                                   np.linalg.norm(ov @ (fit.baseline_write - fit.target_write)), atol=2e-15)
        result[name] = {"attained": True, "outward_ball_contains_target": inside}
    s = F(1, 2)
    b = F(1, 3)
    planned_q = [F(5, 12), F(1, 12), F(5, 12), F(1, 12)]
    assert planned_q[0] * planned_q[1] == planned_q[2] * planned_q[3]
    assert planned_q[0] + planned_q[1] == s and planned_q[2] - planned_q[3] == b
    p = np.array([.25, .25, 5/12, 1/12])
    r = np.array([2., 2., 4., 1.]) / 9
    fit = fit_value_write(K, V, p, r)
    verify_attained(fit, p, K, V)
    assert fit.initial_cross_rank == 1 and fit.final_cross_rank == 2
    assert fit.local_radius.status == "numerical-cross-rank-deficient"
    result["singular_start_reachable"] = {"attained": True, "started_rank_deficient": True}
    return result


def test_outside():
    rational_p = np.array([1., 1., 3., 3.]) / 8.
    assert 2 * F(1, 4) - 1 == -F(1, 2)
    exact_fit = fit_value_write(K, V, rational_p, np.full(4, .25))
    assert not exact_fit.converged and exact_fit.residual_linf == .25

    # E700's literal radial logits, from M=diag(2,1), q=e2 and distance scores.
    weights = np.exp(np.array([-1.5, -1.5, 0., -2.]))
    p = weights / math.fsum(weights)
    s, b = p[0] + p[1], p[2] - p[3]
    x = (1. + b) / (1. - b)
    r_weights = np.array([1., 1., x, 1. / x])
    r = r_weights / math.fsum(r_weights)
    fit = fit_value_write(K, V, p, r)
    visible_gap = 2. * s - 1. + b * b
    # The E700 analytic L1 bound implies L_inf >= -g/4 in two coordinates.
    assert visible_gap < 0 and not fit.converged
    assert fit.residual_linf >= -visible_gap / 4 - 1e-14
    return {"analytic_rational_target": "outside", "e700_radial_target": "outside", "solver_result": "unresolved"}


def test_radius():
    k = np.array([[-1.], [1.]])
    p = np.array([.5, .5])
    fit = fit_value_write(k, k, p, p)
    verify_attained(fit, p, k, k)
    assert fit.accepted_steps == 0
    audited = fit.local_radius
    assert audited.status == "outward-certified-e702-radius"
    assert audited.inverse_residual_upper == 0.
    assert F(audited.euclidean_radius_lower) == F(3, 64)
    assert audited.target_distance_upper == 0. and audited.certified_target_inside_local_ball
    failure = certify_local_radius(k, k, np.zeros(1), p, p, np.array([[4.]]), 1)
    assert failure.status == "inverse-residual-not-below-one" and failure.euclidean_radius_lower is None
    assert failure.inverse_residual_upper == 3.

    down = Context(prec=80, rounding=ROUND_FLOOR)
    up = Context(prec=80, rounding=ROUND_CEILING)
    for exponent in (F(1, 2), F(1, 3), F(31, 32), F(153, 256)):
        lo, hi = _exp_negative_bounds(-exponent.numerator, exponent.denominator, down, up)
        odd_partial = sum((-exponent)**j / math.factorial(j) for j in range(82))
        even_partial = sum((-exponent)**j / math.factorial(j) for j in range(81))
        assert lo <= odd_partial <= even_partial <= hi
        assert hi - lo < F(1, 10**76)
    lo, hi = _exp_negative_bounds(-65, 1, down, up)
    assert lo == 0 and hi == F(1, 2**64)
    for n in (1, 3, 25, 999999999001, (1 << 1000) + 1):
        for d in (1, 5, 128, 19997, (1 << 1000) + 5):
            x = F(n, d)
            enclosed = sqrt_upper(x)
            assert enclosed**2 >= x
            lower, higher = directed_float(F(1, 7), False), directed_float(F(1, 7), True)
            assert F(lower) <= F(1, 7) <= F(higher)
    return {"symmetric_radius": "3/64", "exp_interval_controls": 5, "sqrt_enclosures": 25,
            "bad_inverse_refused": True}


def test_deficient_and_failures(parent=None):
    k = np.array([[-2.], [-1.], [1.], [2.]])
    v = np.array([[-1.], [2.], [-2.], [1.]])
    r = np.full(4, .25)
    p = r + v[:, 0] / 64.
    assert float(p @ k[:, 0]) == 0.
    fit = fit_value_write(k, v, p, r)
    verify_attained(fit, p, k, v)
    assert fit.initial_cross_rank == 0 and fit.local_radius.euclidean_radius_lower is None
    zero_chart = fit_value_write(k * 0., v, p, r)
    assert zero_chart.status == "empty-affine-chart-unresolved"
    constant_write = fit_value_write(k, v * 0 + 7., p, r, post_ov=np.ones((2, 1)))
    assert constant_write.converged and constant_write.post_ov_relative_error == 0.
    empty_relative = fit_value_write(k, v * 0., p, r, post_ov=np.ones((2, 1)))
    assert empty_relative.converged and empty_relative.post_ov_relative_error is None

    for bad_r, reason in ((np.array([.20, .30, .30, .20]), "not-in-pure-dot-span"),
                          (pure_prob(k, np.array([.5])), "not-forward-kl-stationary"),
                          (np.array([0, .5, .25, .25]), "positive-full-support")):
        try:
            fit_value_write(k, v, p, bad_r)
        except ValueFitError as error:
            assert reason in str(error)
        else:
            raise AssertionError("Invalid start was accepted")

    if parent is not None:
        parent = parent.resolve(strict=True)
        assert parent.name == "project_e697.py" and sha256(parent.read_bytes()).hexdigest() == PROJECT_E697_SHA
        sys.path.insert(0, str(parent.parent))
        check = fit_value_write(k, v, p)
        verify_attained(check, p, k, v)
        assert check.baseline_residual_linf == fit.baseline_residual_linf
    return {"cubic_rank_zero_attained": True, "constant_write_attained": True,
            "empty_chart_unresolved": True, "invalid_references_refused": 3,
            "exact_e697_source_lazy_replay": parent is not None}


def test_native_shape(panel_size):
    generator = np.random.default_rng(704283)
    bank = generator.normal(size=(257, 16))
    mixing = generator.normal(size=(16, 16)) / 8.
    values = bank @ mixing + generator.normal(size=bank.shape) / 4.
    an_ov = generator.normal(size=(64, 16))
    design = np.column_stack([np.ones(len(bank)), bank])
    u, _ = np.linalg.qr(design)
    left = generator.normal(size=16)
    start_theta = .2 * left / np.linalg.norm(left)
    r = pure_prob(bank, start_theta)
    jacobian = covariance(r, values, bank)
    numerical = np.column_stack([
        (direct_write(pure_prob(bank, start_theta + axis / 2**17), values)
         - direct_write(pure_prob(bank, start_theta - axis / 2**17), values)) * 2**16
        for axis in np.eye(16)
    ])
    np.testing.assert_allclose(jacobian, numerical, atol=2e-10, rtol=5e-8)
    seconds = []
    largest_residual = 0.
    largest_dose = 0.
    for case in range(panel_size):
        direction = generator.normal(size=len(r))
        direction -= u @ (u.T @ direction)
        p = r + (.10 + .005 * case) * min(r) * direction / max(abs(direction))
        p = p / math.fsum(p)
        since = perf_counter()
        fit = fit_value_write(bank, values, p, r, post_ov=an_ov)
        seconds.append(perf_counter() - since)
        verify_attained(fit, p, bank, values)
        assert fit.initial_cross_rank == fit.final_cross_rank == fit.chart_rank == 16
        assert fit.local_radius.status == "outward-certified-e702-radius"
        largest_residual = max(largest_residual, fit.residual_linf)
        largest_dose = max(largest_dose, fit.probability_tv_vs_r)
    return ({"rows": 257, "key_coordinates": 16, "value_coordinates": 16,
             "fit_cases": panel_size, "full_rank_cases": panel_size,
             "independent_fd_covariance_columns": 16, "all_match": True},
            {"seconds_median": float(np.median(seconds)), "seconds_max": max(seconds),
             "largest_residual_linf": largest_residual, "largest_probability_tv": largest_dose})


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--verified-e697-source", type=Path)
    args.add_argument("--panel-size", type=int, choices=range(1, 33), default=12)
    args.add_argument("--profile", action="store_true")
    conf = args.parse_args()
    shape, profile = test_native_shape(conf.panel_size)
    receipt = {"study": "kam-e704-fixed-key-value-refit-generated-v1", "generated_only": True,
               "reachable": test_family(), "outside_controls": test_outside(), "radius": test_radius(),
               "singular_and_boundary": test_deficient_and_failures(conf.verified_e697_source), "shape": shape}
    if conf.profile:
        receipt["local_cpu_profile"] = profile
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
