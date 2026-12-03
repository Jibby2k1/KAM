"""Independent deterministic tests for E697, with no model artifacts."""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
import json
import math

import numpy as np

from project_e697 import ProjectionError, fit_fixed_keys


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = np.exp(x - max(x))
    return shifted / math.fsum(shifted)


def require_failure(reason: str, *args, **kwargs) -> dict:
    try:
        fit_fixed_keys(*args, **kwargs)
    except ProjectionError as error:
        assert error.reason == reason, (reason, error.reason, error.diagnostics)
        return error.diagnostics
    raise AssertionError(f"expected refusal {reason}")


def decimal_kl(teacher: np.ndarray, fit: np.ndarray) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 80
        p = [Decimal.from_float(float(x)) for x in teacher]
        q = [Decimal.from_float(float(x)) for x in fit]
        return sum(pi * (pi / qi).ln() + qi - pi for pi, qi in zip(p, q, strict=True))


def rational_antipodal(p: list[Fraction]) -> list[Fraction]:
    a, b = p[0] - p[1], p[2] - p[3]
    s = (1 + a**2 - b**2) / 2
    return [(s + a) / 2, (s - a) / 2, (1 - s + b) / 2, (1 - s - b) / 2]


def finite_controls() -> dict:
    keys = np.array([[1.0, 0], [-1.0, 0], [0.0, 1], [0.0, -1]])
    values = np.column_stack((keys, keys[:, 0] ** 2, -keys[:, 0] ** 2, np.ones(4)))
    source = [Fraction(9, 20), Fraction(3, 10), Fraction(3, 20), Fraction(1, 10)]
    teacher = np.array(source, dtype=np.float64)
    expected = np.array(rational_antipodal(source), dtype=np.float64)
    out = fit_fixed_keys(keys, teacher, values)
    assert max(abs(out.r - expected)) < 4e-13
    assert max(abs(out.value_difference - [0, 0, 0.24, -0.24, 0])) < 4e-13
    assert abs(Decimal.from_float(out.native_kl) - decimal_kl(teacher, out.r)) < Decimal("1e-15")

    # Inside the fixed-key family: the score residual, KL and all value writes vanish.
    expressed = softmax(keys @ np.array([0.125, -0.625]))
    inside = fit_fixed_keys(keys, expressed, values)
    assert inside.native_kl < 1e-29
    assert max(abs(inside.score_residual)) < 1e-14
    assert max(abs(inside.value_difference)) < 1e-14

    # An exact reparameterization introduces redundant directions and a constant.
    redundant = np.column_stack((keys[:, 0] + 4 * keys[:, 1], 8 * keys[:, 1], keys[:, 0], np.ones(4)))
    dup = fit_fixed_keys(redundant, teacher, values)
    assert dup.diagnostics["rank"] == dup.diagnostics["exact_binary64_affine_rank_if_computed"] == 2
    assert max(abs(dup.r - out.r)) < 4e-13
    assert max(abs(dup.value_difference - out.value_difference)) < 8e-13

    # A true near-dependence above the registered relative floor is retained.
    recipe = 2.0 ** -28
    near = np.column_stack((keys[:, 0], keys[:, 0] + recipe * keys[:, 1]))
    keep = fit_fixed_keys(near, teacher, values)
    assert keep.diagnostics["rank"] == 2
    assert max(abs(keep.r - expected)) < 3e-10
    # A true mode below the cutoff fails instead of silently changing the family.
    nearly_same = np.column_stack((keys[:, 0], keys[:, 0] + 2.0**-50 * keys[:, 1]))
    rejected = require_failure("key-rank-unresolved-at-binary64-cutoff", nearly_same, teacher, values)
    assert rejected["rank"] == 1 and rejected["exact_binary64_affine_rank_if_computed"] == 2

    # A probability near-tie has a nonzero KL of order 1e-18. The direct entropy
    # formula loses precision here, so compare to independently evaluated Decimal.
    nearly_tied = np.array([0.25 + 5e-10, 0.25 + 5e-10, 0.25 - 5e-10, 0.25 - 5e-10])
    tie = fit_fixed_keys(keys, nearly_tied, values)
    assert np.array_equal(tie.r, np.full(4, 0.25))
    assert tie.native_kl > 0 and abs(Decimal.from_float(tie.native_kl) / decimal_kl(nearly_tied, tie.r) - 1) < Decimal("1e-12")

    # Rank zero with nonuniform base is a fixed distribution; constant and
    # unconstrained value columns are distinct, even though no key weight is fit.
    offsets = np.array([-1.0, -2.0, -3.0, -4.0])
    zero = fit_fixed_keys(np.ones_like(keys), teacher, values, base_log_weights=offsets)
    assert zero.diagnostics["rank"] == zero.diagnostics["exact_binary64_affine_rank_if_computed"] == 0
    assert max(abs(zero.r - softmax(offsets))) < 1e-15 and np.all(zero.affine_value_difference == 0)
    single = fit_fixed_keys(np.ones((1,2)), np.ones(1), np.ones((1,1)))
    assert single.r[0] == 1 and single.native_kl == 0 and single.diagnostics["rank"] == 0
    empty = fit_fixed_keys(np.empty((4,0)), teacher, np.empty((4,0)))
    assert empty.diagnostics["rank"] == 0 and np.array_equal(empty.r, np.full(4, 0.25))

    # For a two-group key, the fit preserves teacher mass per group and
    # the conditional distribution within each group is the supplied base.
    labels = np.array([0., 1., 0., 1.])
    theory = np.empty_like(teacher)
    for group in (labels == 0, labels == 1):
        theory[group] = softmax(offsets[group]) * np.sum(teacher[group])
    basefit = fit_fixed_keys(labels[:, None], teacher, values, base_log_weights=offsets)
    assert max(abs(basefit.r - theory)) < 8e-13
    shifted_base = fit_fixed_keys(labels[:, None], teacher, values, base_log_weights=offsets + 10)
    assert np.array_equal(shifted_base.r, basefit.r)

    require_failure("keys-requires-float64-array", keys.astype(np.float32), teacher, values)
    require_failure("source-probabilities-not-positive", keys, np.array([0.5,0.1,0.4,0.0]), values)
    require_failure("source-probabilities-not-normalized", keys, teacher * 0.9, values)
    require_failure("row-shape", keys, teacher[:-1], values)
    require_failure("base-log-weights-shape", keys, teacher, values, base_log_weights=np.ones(5))
    require_failure("fitted-probabilities-not-positive", np.zeros_like(keys), teacher, values,
                    base_log_weights=np.array([0.,-1000.,-1001.,-1002.]))
    return {
        "antipodal": {"rank": out.diagnostics["rank"], "native_kl": format(out.native_kl, ".12f"),
                      "x_indicator_write": format(out.value_difference[2], ".12f")},
        "within_family": {"kl_below_1e_minus_29": True},
        "near_probability_tie": {"native_kl": format(tie.native_kl, ".10g")},
        "true_near_dependent_direction_retained_or_rejected": [keep.diagnostics["rank"], rejected["rank"]],
        "zero_rank_checks": 3,
        "nonuniform_base_oracles_checked": 2,
        "generated_refusal_controls": 7,
    }


def shaped_controls() -> dict:
    rng = np.random.Generator(np.random.PCG64(697019))
    projected = native = affine = 0.0
    steps = 0
    cols = 16
    runs = 0
    for run in range(96):
        keys = rng.standard_normal((257, cols))
        weights = rng.standard_normal(cols) / np.sqrt(cols)
        base = rng.standard_normal(257) * 0.3
        values = np.column_stack((keys[:, :4], rng.standard_normal((257, 12))))
        dose = (0.0, 0.04, 0.25, 1.0, 2.0, 4.0)[run % 6]
        scores = keys @ weights - dose * np.mean(keys**2, axis=1) + base
        p = softmax(scores)
        result = fit_fixed_keys(keys, p, values, base_log_weights=base)
        assert result.diagnostics["rank"] == cols and result.r.shape == (257,)
        oracle_kl = decimal_kl(p, result.r)
        assert abs(oracle_kl - Decimal.from_float(result.native_kl)) < Decimal("1e-12")
        assert max(abs(result.value_difference[:4])) < 2e-12
        if dose == 0.0:
            assert result.native_kl < 1e-27
        else:
            assert result.native_kl > 1e-7
        projected = max(projected, result.diagnostics["projected_residual_linf"])
        native = max(native, result.diagnostics["original_direct_moment_residual_linf"])
        affine = max(affine, result.diagnostics["affine_value_residual_linf_scaled"])
        steps = max(steps, result.diagnostics["iterations"])
        runs += 1
    return {"rows": runs, "bank_width": 257, "key_columns": 16, "value_columns": 16,
            "max_projected_residual_linf_rounded_up_1e_minus_13_units": math.ceil(projected / 1e-13),
            "max_original_direct_residual_linf_rounded_up_1e_minus_13_units": math.ceil(native / 1e-13),
            "max_affine_residual_scaled_rounded_up_1e_minus_13_units": math.ceil(affine / 1e-13),
            "max_newton_steps": steps}


if __name__ == "__main__":
    print(json.dumps({"study": "kam-e697-model-independent-projection-fixture-v1",
                      "analytic_controls": finite_controls(), "shaped_controls": shaped_controls()},
                     sort_keys=True, indent=2, allow_nan=False))
