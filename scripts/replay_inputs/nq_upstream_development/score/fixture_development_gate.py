"""Invented-only tests for the Natural Questions development gate."""

import json

import numpy as np

import development_gate as gate


def fails(callback, message):
    try:
        callback()
    except ValueError as error:
        assert message in str(error), error
    else:
        raise AssertionError("accepted invalid fabricated input")


def invented_roster(count0=28, count1=28):
    ids = [f"invented-article-{index}" for index in range(count0 + count1)]
    bands = np.repeat([0, 1], [count0, count1])
    return ids, bands


def stock_scores(count, contrast=.25, intact_offset=.5):
    shape = (count, *gate.STATE_SHAPE)
    removed = np.full(shape, -3., dtype=np.float32)
    return np.stack((removed + intact_offset, removed, removed + contrast), axis=-1)


def matched_scores(mask, scale=1.):
    shape = (len(mask), *gate.STATE_SHAPE)
    removed = np.full(shape, -3., dtype=np.float64)
    # Positive selected effects in fits 731201 and 731211, negative in the third.
    shift = np.broadcast_to(np.asarray([.25, .125, -.0625]).reshape(1, 3, 1, 1), shape).copy()
    shift[:, :, 1, 1] += .125
    scores = np.stack((removed, removed + scale * shift), axis=-1)
    scores[~mask] = np.nan
    return scores


def source_and_physics():
    assert gate.source_gate(*invented_roster(28, 20))["passed"]
    assert not gate.source_gate(*invented_roster(28, 19))["passed"]
    assert not gate.source_gate([], [])["passed"]
    ids, bands = invented_roster()
    physical = np.zeros(len(ids), dtype=bool)
    physical[:7], physical[28:45] = True, True
    result = gate.geometry_gate(ids, bands, physical)
    assert result["meets_total"] and not result["meets_each_band"] and not result["passed"]
    physical[7], physical[44] = True, False
    assert gate.geometry_gate(ids, bands, physical)["passed"]
    duplicates = [*ids[:-1], ids[0]]
    fails(lambda: gate.geometry_gate(duplicates, bands, physical), "duplicate source article")
    fails(lambda: gate.geometry_gate(ids, bands, physical.astype(int)), "one Boolean")
    fails(lambda: gate.geometry_gate(ids, bands, np.broadcast_to(physical[:, None], (len(ids), 3))), "one Boolean")
    fails(lambda: gate.source_gate(*invented_roster(29, 20)), "28 frozen")
    return ids, bands, physical


def stock_check(ids, bands):
    sample = stock_scores(len(ids))
    lengths = np.repeat([1, 3], len(ids) // 2)
    first = sample.copy()
    summed = sample * lengths[:, None, None, None, None]
    result = gate.stock_gate(sample, ids, bands, first=first, summed=summed, answer_tokens=lengths)
    estimate = result["measures"]["mean"]["sham_minus_removed"]["all"]
    assert result["passed"] and all(result["checks"].values())
    assert estimate["mean"] == .25 and estimate["ci95"] == [.25, .25]
    assert estimate["positive_articles"] == len(ids)
    assert result["measures"]["sum"]["sham_minus_removed"]["all"]["mean"] == .5
    assert result["measures"]["first_token"]["units"] == "nats"

    small = gate.stock_gate(stock_scores(len(ids), contrast=.0625), ids, bands)
    assert not small["passed"] and small["checks"]["lower_ci_above_zero"] and not small["checks"]["mean_reaches_target"]
    heterogeneous = stock_scores(len(ids), contrast=.375)
    heterogeneous[:5, ..., 2] = heterogeneous[:5, ..., 1] - 2.
    interval_stop = gate.stock_gate(heterogeneous, ids, bands)
    assert interval_stop["checks"]["mean_reaches_target"] and not interval_stop["checks"]["lower_ci_above_zero"]
    assert not interval_stop["passed"]
    reversed_worlds = gate.stock_gate(sample[..., [0, 2, 1]], ids, bands)
    assert not reversed_worlds["passed"] and reversed_worlds["measures"]["mean"]["sham_minus_removed"]["all"]["mean"] == -.25

    altered = sample.copy()
    altered[:, 2, :, :, 2] = altered[:, 2, :, :, 1] - .0625
    fixed_fit = gate.stock_gate(altered, ids, bands)
    assert fixed_fit["checks"]["mean_reaches_target"] and not fixed_fit["checks"]["every_fit_positive"]
    altered = sample.copy()
    altered[:, :, 1, 1, 2] = altered[:, :, 1, 1, 1] - .0625
    arm_age = gate.stock_gate(altered, ids, bands)
    assert arm_age["checks"]["mean_reaches_target"] and not arm_age["checks"]["every_arm_age_positive"]
    altered = sample.copy()
    altered[:, 2, :, :, 0] = altered[:, 2, :, :, 1] - .0625
    assert not gate.stock_gate(altered, ids, bands)["checks"]["every_fit_intact_better_than_removed"]

    invalid = sample.copy()
    invalid[0, 0, 0, 0, 1] = np.nan
    fails(lambda: gate.stock_gate(invalid, ids, bands), "finite and nonpositive")
    fails(lambda: gate.stock_gate(sample[..., :2], ids, bands), "score axes")
    fails(lambda: gate.stock_gate(sample, ids, bands, summed=summed), "token counts")
    fails(lambda: gate.stock_gate(sample, ids, bands, summed=summed + .25, answer_tokens=lengths), "same target length")
    fails(lambda: gate.stock_gate(sample, ids, bands, first=first + .25, answer_tokens=lengths), "one-token answer")
    return result


def matched_check(ids, bands, mask):
    scores = matched_scores(mask)
    lengths = np.repeat([1, 3], len(ids) // 2)
    result = gate.matched_gate(scores, mask, ids, bands, first=scores.copy(),
                               summed=scores * lengths[:, None, None, None, None], answer_tokens=lengths)
    assert result["passed"] and all(result["checks"].values())
    group = result["measures"]["mean"]
    admitted = group["admitted_sham_minus_removed_donor"]
    expanded = group["all_eligible_unavailable_zero"]
    individual = np.mean(scores[mask][..., 1] - scores[mask][..., 0], axis=(1, 2, 3))
    np.testing.assert_allclose(admitted["all"]["mean"], individual.mean())
    np.testing.assert_allclose(expanded["all"]["mean"], individual.mean() * mask.mean())
    assert admitted["by_fit"]["731221"]["mean"] < 0.
    assert admitted["all"]["ties"] == 0 and expanded["all"]["ties"] == (~mask).sum()
    assert admitted["descriptive_late_interaction"]["all"]["mean"] == .125

    one_positive = scores.copy()
    for fit, contrast in enumerate((.75, -.09375, -.09375)):
        one_positive[mask, fit, :, :, 1] = one_positive[mask, fit, :, :, 0] + contrast
    fixed_fit_stop = gate.matched_gate(one_positive, mask, ids, bands)
    assert fixed_fit_stop["checks"]["positive_mean"] and fixed_fit_stop["checks"]["lower_ci_above_zero"]
    assert not fixed_fit_stop["checks"]["at_least_two_fits_positive"] and not fixed_fit_stop["passed"]

    swapped = gate.matched_gate(scores[..., ::-1], mask, ids, bands)
    assert not swapped["passed"]
    assert swapped["measures"]["mean"]["admitted_sham_minus_removed_donor"]["all"]["mean"] == -admitted["all"]["mean"]
    invalid = scores.copy()
    invalid[~mask] = 0.
    fails(lambda: gate.matched_gate(invalid, mask, ids, bands), "explicit NaNs")
    invalid = scores.copy()
    invalid[0, 0, 0, 0, 0] = np.nan
    fails(lambda: gate.matched_gate(invalid, mask, ids, bands), "finite and nonpositive")
    fails(lambda: gate.matched_gate(scores, np.zeros_like(mask), ids, bands), "conditional on")
    return result


def resampling_reference():
    values = np.arange(1., 25.)
    article_matrix = np.column_stack((values, -values, values**2))
    indices = np.random.Generator(np.random.PCG64(901249)).integers(0, len(values), (20_000, len(values)), dtype=np.int64)
    assert np.array_equal(indices, gate.article_draws(len(values)))
    draws = gate.multiplicities(indices)
    actual = gate.bootstrap_means(article_matrix, draws)
    independent = article_matrix[indices].mean(axis=1)
    np.testing.assert_allclose(actual, independent, rtol=2e-15, atol=2e-13)
    assert np.array_equal(actual[:, 0], -actual[:, 1])
    assert np.all(draws.sum(axis=1) == len(values)) and (draws > 1.).any()
    summary = gate.view_summary(article_matrix, draws)
    np.testing.assert_allclose(summary[0]["ci95"], np.quantile(independent[:, 0], [.025, .975]))
    np.testing.assert_allclose(summary[1]["ci95"], -np.asarray(summary[0]["ci95"])[::-1])


if __name__ == "__main__":
    ids, bands, mask = source_and_physics()
    stock = stock_check(ids, bands)
    matched = matched_check(ids, bands, mask)
    resampling_reference()
    for result in (stock, matched):
        raw = json.dumps(result, allow_nan=False)
        assert not any(identifier in raw for identifier in ids)
    print("Invented source, dose and score eligibility, sign reversals, duplicate rejection and shared article bootstrap passed.")
