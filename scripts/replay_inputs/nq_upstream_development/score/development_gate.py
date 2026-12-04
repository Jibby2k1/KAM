"""Aggregate Natural Questions development scores by whole article."""

import numpy as np


SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
AGES = (64, 256)
BANDS = ("2k-4k", "4k-8k")
STOCK_WORLDS = ("intact", "removed", "sham")
PATCH_WORLDS = ("removed_donor", "sham_donor")
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 901249
SOURCE_REQUIRED, SOURCE_PER_BAND = 48, 20
PHYSICAL_REQUIRED, PHYSICAL_PER_BAND = 24, 8
STOCK_TARGET = .10
STATE_SHAPE = (len(SEEDS), len(ARMS), len(AGES))
UNITS = {"mean": "nats_per_answer_token", "first_token": "nats", "sum": "nats"}
SOURCE_CAP_PER_BAND = 28
BOOTSTRAP = {"unit": "whole_article", "draws": BOOTSTRAP_DRAWS, "generator": "PCG64",
             "seed": BOOTSTRAP_SEED, "interval": "two_sided_95_percentile"}


def require(check, message):
    if not check:
        raise ValueError(message)


def roster(article_ids, width_band):
    """Validate rows before aggregation. Identities never enter the result."""
    ids = np.asarray(article_ids, dtype=object)
    bands = np.asarray(width_band)
    require(ids.ndim == 1 and ids.shape == bands.shape and len(ids) <= SOURCE_CAP_PER_BAND * len(BANDS),
            "expected one roster ID and width band for each source article")
    if not len(ids):
        return np.empty(0, dtype=np.int64)
    is_integer = lambda value: isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
    numeric = all(is_integer(value) and int(value) >= 0 for value in ids)
    named = all(isinstance(value, str) and bool(value.strip()) for value in ids)
    require(numeric or named, "use one consistent type of nonempty opaque article ID")
    canonical = [int(value) for value in ids] if numeric else list(ids)
    require(len(set(canonical)) == len(canonical), "duplicate source article IDs")
    require(bands.dtype.kind in "iu" and np.isin(bands, (0, 1)).all(), "expected the frozen width band indices 0 and 1")
    bands = bands.astype(np.int64, copy=False)
    require(np.bincount(bands, minlength=len(BANDS)).max() <= SOURCE_CAP_PER_BAND,
            "width band contains more than the 28 frozen articles")
    return bands


def band_counts(bands):
    return {band: int(np.count_nonzero(bands == index)) for index, band in enumerate(BANDS)}


def source_summary(bands):
    result = band_counts(bands)
    meets_total = len(bands) >= SOURCE_REQUIRED
    meets_bands = all(amount >= SOURCE_PER_BAND for amount in result.values())
    return {"articles": len(bands), "eligible_by_band": result, "required_articles": SOURCE_REQUIRED,
            "required_each_band": SOURCE_PER_BAND, "meets_total": meets_total, "meets_each_band": meets_bands,
            "passed": meets_total and meets_bands}


def source_gate(article_ids, width_band):
    return source_summary(roster(article_ids, width_band))


def physical_mask(flag, articles):
    mask = np.asarray(flag)
    require(mask.shape == (articles,) and mask.dtype == np.bool_, "expected one Boolean physical decision per article")
    return mask


def geometry_summary(bands, mask):
    source = source_summary(bands)
    admitted = int(mask.sum())
    coverage = band_counts(bands[mask])
    meets_total = admitted >= PHYSICAL_REQUIRED
    meets_bands = all(amount >= PHYSICAL_PER_BAND for amount in coverage.values())
    return {"source": source, "admitted_articles": admitted, "unavailable_articles": len(bands) - admitted,
            "admitted_by_band": coverage, "required_articles": PHYSICAL_REQUIRED,
            "required_each_band": PHYSICAL_PER_BAND, "meets_total": meets_total, "meets_each_band": meets_bands,
            "passed": source["passed"] and meets_total and meets_bands}


def geometry_gate(article_ids, width_band, physical):
    bands = roster(article_ids, width_band)
    return geometry_summary(bands, physical_mask(physical, len(bands)))


def score_words(values, mask, worlds):
    array = np.asarray(values)
    require(array.shape == (len(mask), *STATE_SHAPE, len(worlds))
            and array.dtype.kind == "f" and array.dtype.itemsize in (4, 8), "teacher-forced score axes or dtype differ")
    selected = array[mask]
    require(np.isfinite(selected).all() and (selected <= 0.).all(),
            "every admitted teacher-forced log probability must be finite and nonpositive")
    require(np.isnan(array[~mask]).all(), "unavailable articles must contain explicit NaNs in every state and world")
    return array.astype(np.float64, copy=False)


def score_bundle(mean, mask, worlds, *, first, summed, answer_tokens):
    measures = {"mean": score_words(mean, mask, worlds)}
    if first is not None:
        measures["first_token"] = score_words(first, mask, worlds)
    if summed is not None:
        measures["sum"] = score_words(summed, mask, worlds)
        require(answer_tokens is not None, "answer token counts are required to verify summed log likelihood")

    if answer_tokens is not None:
        tokens = np.asarray(answer_tokens)
        require(tokens.shape == mask.shape and tokens.dtype.kind in "iu"
                and ((tokens >= 1) & (tokens <= 32)).all(), "invalid verified answer-token counts")
        reference = measures["mean"][mask]
        tolerance = 8. * np.finfo(np.float32).eps
        if summed is not None:
            totals = measures["sum"][mask]
            lengths = tokens[mask].reshape((-1,) + (1,) * (reference.ndim - 1))
            require(np.allclose(totals, reference * lengths, rtol=tolerance, atol=tolerance),
                    "mean and summed scores do not use the same target length")
        if first is not None:
            single = mask & (tokens == 1)
            require(np.allclose(measures["first_token"][single], measures["mean"][single],
                                rtol=tolerance, atol=tolerance), "one-token answer and first-token scores differ")
    if first is not None and summed is not None:
        totals, initial = (measures[name][mask] for name in ("sum", "first_token"))
        require((totals <= initial + tolerance * np.maximum(1., np.abs(initial))).all(),
                "summed log likelihood cannot exceed first-token log likelihood")
    return measures


def article_draws(articles):
    require(type(articles) is int and articles > 0, "whole-article bootstrap has no articles")
    return np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, articles, size=(BOOTSTRAP_DRAWS, articles), dtype=np.int64,
    )


def multiplicities(indices):
    require(indices.ndim == 2 and indices.shape[1] > 0 and indices.dtype == np.int64
            and ((indices >= 0) & (indices < indices.shape[1])).all(), "invalid whole-article draw indices")
    counts = np.zeros(indices.shape, dtype=np.int16)
    np.add.at(counts, (np.arange(len(indices))[:, None], indices), 1)
    return counts.astype(np.float64)


def bootstrap_means(per_article, draws):
    require(per_article.ndim == 2 and per_article.shape[0] == draws.shape[1]
            and np.isfinite(per_article).all(), "per-article bootstrap measurement alignment differs")
    return (draws @ per_article) / per_article.shape[0]


def view_summary(per_article, draws):
    estimates = per_article.mean(axis=0)
    intervals = np.quantile(bootstrap_means(per_article, draws), [.025, .975], axis=0, method="linear").T
    positive = (per_article > 0.).sum(axis=0)
    negative = (per_article < 0.).sum(axis=0)
    return [
        {"mean": float(estimate), "ci95": interval.tolist(), "positive_articles": int(pos),
         "negative_articles": int(neg), "ties": int(len(per_article) - pos - neg)}
        for estimate, interval, pos, neg in zip(estimates, intervals, positive, negative, strict=True)
    ]


def signed_summary(values, draws, *, interaction=False):
    require(values.shape == (draws.shape[1], *STATE_SHAPE), "signed contrasts lost their whole-article blocks")
    per_article = [values.mean(axis=(1, 2, 3)), *values.mean(axis=(2, 3)).T,
                   *values.mean(axis=1).reshape(len(values), -1).T]
    if interaction:
        delta = (values[:, :, 1, 1] - values[:, :, 1, 0]) - (values[:, :, 0, 1] - values[:, :, 0, 0])
        per_article += [delta.mean(axis=1), *delta.T]
    summaries = iter(view_summary(np.column_stack(per_article), draws))
    result = {"all": next(summaries), "by_fit": {str(seed): next(summaries) for seed in SEEDS},
              "by_arm_age": {arm: {str(age): next(summaries) for age in AGES} for arm in ARMS}}
    if interaction:
        result["descriptive_late_interaction"] = {
            "all": next(summaries), "by_fit": {str(seed): next(summaries) for seed in SEEDS},
        }
    return result


def world_means(values, worlds):
    return dict(zip(worlds, values.mean(axis=(0, 1, 2, 3)).tolist(), strict=True))


def positive_points(by_fit):
    return sum(summary["mean"] > 0. for summary in by_fit.values())


def stock_gate(mean, article_ids, width_band, *, first=None, summed=None, answer_tokens=None):
    """Assess whether stock scores respond to removal on the frozen development panel."""
    bands = roster(article_ids, width_band)
    source = source_summary(bands)
    require(source["passed"], "stock scoring is conditional on the frozen source gate")
    bundles = score_bundle(mean, np.ones(len(bands), dtype=bool), STOCK_WORLDS, first=first,
                           summed=summed, answer_tokens=answer_tokens)
    draws = multiplicities(article_draws(len(bands)))
    estimates = {}
    for name, values in bundles.items():
        intact, removed, sham = np.moveaxis(values, -1, 0)
        estimates[name] = {
            "units": UNITS[name], "world_means": world_means(values, STOCK_WORLDS),
            "sham_minus_removed": signed_summary(sham - removed, draws),
            "intact_minus_removed": signed_summary(intact - removed, draws),
            "intact_minus_sham": signed_summary(intact - sham, draws),
        }
    target = estimates["mean"]["sham_minus_removed"]
    checks = {"mean_reaches_target": target["all"]["mean"] >= STOCK_TARGET,
              "lower_ci_above_zero": target["all"]["ci95"][0] > 0.,
              "every_fit_positive": positive_points(target["by_fit"]) == len(SEEDS),
              "every_arm_age_positive": all(result["mean"] > 0. for group in target["by_arm_age"].values()
                                            for result in group.values()),
              "every_fit_intact_better_than_removed": positive_points(
                  estimates["mean"]["intact_minus_removed"]["by_fit"]) == len(SEEDS)}
    return {"source": source, "bootstrap": BOOTSTRAP.copy(), "units": "nats_per_answer_token",
            "target": STOCK_TARGET, "checks": checks, "passed": all(checks.values()), "measures": estimates}


def matched_gate(mean, physical, article_ids, width_band, *, first=None, summed=None, answer_tokens=None):
    """Grade the admitted donor comparison after the owner authenticates a stock pass."""
    bands = roster(article_ids, width_band)
    mask = physical_mask(physical, len(bands))
    geometry = geometry_summary(bands, mask)
    require(geometry["passed"], "matched scoring is conditional on the frozen source and physical gates")
    bundles = score_bundle(mean, mask, PATCH_WORLDS, first=first, summed=summed, answer_tokens=answer_tokens)
    draws = multiplicities(article_draws(int(mask.sum())))
    full_draws = multiplicities(article_draws(len(bands)))
    estimates = {}
    for name, values in bundles.items():
        removed, sham = np.moveaxis(values[mask], -1, 0)
        contrast = sham - removed
        all_eligible = np.zeros((len(bands), *STATE_SHAPE), dtype=np.float64)
        all_eligible[mask] = contrast
        estimates[name] = {
            "units": UNITS[name], "admitted_world_means": world_means(values[mask], PATCH_WORLDS),
            "admitted_sham_minus_removed_donor": signed_summary(contrast, draws, interaction=True),
            "all_eligible_unavailable_zero": signed_summary(all_eligible, full_draws, interaction=True),
        }
    target = estimates["mean"]["admitted_sham_minus_removed_donor"]
    checks = {"positive_mean": target["all"]["mean"] > 0., "lower_ci_above_zero": target["all"]["ci95"][0] > 0.,
              "at_least_two_fits_positive": positive_points(target["by_fit"]) >= 2}
    return {"geometry": geometry, "bootstrap": BOOTSTRAP.copy(), "units": "nats_per_answer_token",
            "checks": checks, "passed": all(checks.values()), "measures": estimates}
