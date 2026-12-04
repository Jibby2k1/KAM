"""Fit the registered temporal prediction and grade frozen whole-family errors."""

from dataclasses import dataclass

import numpy as np


FEATURES = (
    "mean_prompt_width",
    "worst_margin_192",
    "worst_margin_change_128_192",
    "abs_letter_bias_192",
    "abs_letter_bias_change_128_192",
    "mean_evidence_null_auc_192",
    "mean_evidence_null_auc_change_128_192",
    "gold_top4_hit_192",
    "gold_top4_hit_change_128_192",
    "null_top4_hit_192",
    "null_top4_hit_change_128_192",
    "raw_distance_settling",
    "minimax_connection_settling",
)
TARGETS = (
    "worst_margin_change_192_256",
    "gold_minus_null_top4_hit_change_192_256",
    "abs_letter_bias_change_192_256",
    "signed_letter_bias_change_192_256",
)
SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
RIDGE = 0.01


def paired_rows(value, field_count):
    data = np.asarray(value, dtype=np.float64)
    if (data.ndim != 4 or data.shape[:2] != (len(SEEDS), len(ARMS))
            or data.shape[2] < 2 or data.shape[3] != field_count or not np.isfinite(data).all()):
        raise ValueError("expected complete finite fit, arm, family and field axes")
    return data


@dataclass(frozen=True)
class RidgeFit:
    mean: np.ndarray
    scale: np.ndarray
    base_coefficients: np.ndarray
    augmented_coefficients: np.ndarray

    def design(self, features, count):
        features = paired_rows(features, len(FEATURES))
        scaled = np.zeros_like(features)
        np.divide(features - self.mean, self.scale, out=scaled, where=self.scale != 0)
        families = features.shape[2]
        intercepts = np.repeat(np.eye(len(SEEDS) * len(ARMS)), families, axis=0)
        return np.concatenate((intercepts, scaled[..., :count].reshape(-1, count)), axis=1)

    def predict(self, features):
        features = paired_rows(features, len(FEATURES))
        shape = (*features.shape[:3], len(TARGETS))
        base = self.design(features, len(FEATURES) - 1) @ self.base_coefficients
        augmented = self.design(features, len(FEATURES)) @ self.augmented_coefficients
        return base.reshape(shape), augmented.reshape(shape)


def fit_ridge(features, targets):
    features = paired_rows(features, len(FEATURES))
    targets = paired_rows(targets, len(TARGETS))
    if features.shape[:3] != targets.shape[:3]:
        raise ValueError("development features and targets disagree on family count")
    mean = np.mean(features, axis=(0, 1, 2), dtype=np.float64)
    scale = np.std(features, axis=(0, 1, 2), dtype=np.float64)
    # An exact constant column can have nonzero computed variance after summation.
    spread = np.ptp(features, axis=(0, 1, 2))
    scale[spread == 0] = 0
    basis = RidgeFit(mean, scale, None, None)
    flat_targets = targets.reshape(-1, len(TARGETS))
    intercept_count = len(SEEDS) * len(ARMS)
    fitted = []
    for count in (len(FEATURES) - 1, len(FEATURES)):
        design = basis.design(features, count)
        penalty = np.diag([0.0] * intercept_count + [RIDGE] * count) * len(design)
        fitted.append(np.linalg.solve(design.T @ design + penalty, design.T @ flat_targets))
    return RidgeFit(mean, scale, *fitted)


def stratified_draws(folds, draws, seed):
    folds = np.asarray(folds)
    if folds.ndim != 1 or set(folds.tolist()) != {0, 1}:
        raise ValueError("exactly two held-fold labels are required")
    rng = np.random.Generator(np.random.PCG64(seed))
    indices = [np.flatnonzero(folds == fold) for fold in (0, 1)]
    return np.concatenate([rng.choice(group, (draws, len(group)), replace=True) for group in indices], axis=1)


def summary(base, augmented):
    base_error = np.mean(base, axis=0, dtype=np.float64)
    augmented_error = np.mean(augmented, axis=0, dtype=np.float64)
    if not np.isfinite(base_error + augmented_error).all():
        raise ValueError("relative error comparison requires finite squared errors")
    return relative_reduction(base_error, augmented_error)


def relative_reduction(base_error, augmented_error):
    result = np.full(np.shape(base_error), np.nan, dtype=np.float64)
    return np.divide(base_error - augmented_error, base_error, out=result, where=base_error > 0)


def number(value):
    return float(value) if np.isfinite(value) else None


def reference_distribution(base_residual, incremental_prediction, folds, difficulty, draws=4096):
    if base_residual.shape != incremental_prediction.shape or base_residual.shape[1:] != (3, 2):
        raise ValueError("reference requires complete primary residual vectors")
    rng = np.random.Generator(np.random.PCG64(820382))
    bands = []
    for fold in (0, 1):
        names = np.flatnonzero(folds == fold)
        ordered = names[np.argsort(difficulty[names], kind="stable")]
        bands.extend(np.split(ordered, [len(ordered) // 2]))
    denominator = np.mean(np.square(base_residual), dtype=np.float64)
    result = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        shuffled = np.arange(len(base_residual))
        for group in bands:
            shuffled[group] = rng.permutation(group)
        difference = base_residual[shuffled] - incremental_prediction
        changed = np.mean(np.square(difference), dtype=np.float64)
        result[index] = (denominator - changed) / denominator
    return np.quantile(result, [0.025, 0.5, 0.975]).tolist()


def grade_frozen_predictions(base, augmented, targets, features, folds, *, draws=20000, reference_draws=4096):
    base, augmented, targets = [paired_rows(value, len(TARGETS)) for value in (base, augmented, targets)]
    features = paired_rows(features, len(FEATURES))
    if not (base.shape == augmented.shape == targets.shape and features.shape[:3] == targets.shape[:3]):
        raise ValueError("held predictions, features and targets disagree on family count")
    if np.shape(folds) != (targets.shape[2],):
        raise ValueError("each family must have one held fold")
    folds = np.asarray(folds)
    sampled = stratified_draws(folds, draws, 820381)
    base_residual, augmented_residual = targets - base, targets - augmented
    # Family is the first axis for each aggregation and reindexing.
    base_square = np.moveaxis(np.square(base_residual), 2, 0)
    augmented_square = np.moveaxis(np.square(augmented_residual), 2, 0)
    by_family_base = base_square.mean(axis=(1, 2))
    by_family_augmented = augmented_square.mean(axis=(1, 2))
    effect = summary(by_family_base, by_family_augmented)
    per_draw_base = by_family_base[sampled].mean(axis=1)
    per_draw_augmented = by_family_augmented[sampled].mean(axis=1)
    boot = relative_reduction(per_draw_base, per_draw_augmented)
    intervals = np.quantile(boot, [0.025, 0.975], axis=0)
    by_fit = summary(base_square.mean(axis=2), augmented_square.mean(axis=2))
    by_arm = summary(base_square.mean(axis=1), augmented_square.mean(axis=1))
    endpoints = {}
    for index, target in enumerate(TARGETS):
        lower, upper = intervals[:, index]
        fit_effects = {str(seed): number(value) for seed, value in zip(SEEDS, by_fit[:, index], strict=True)}
        arm_effects = {arm: number(value) for arm, value in zip(ARMS, by_arm[:, index], strict=True)}
        if not np.isfinite(effect[index]):
            status = "zero_baseline_error"
        elif not np.isfinite(lower):
            status = "zero_baseline_error_in_resample"
        else:
            status = "estimated"
        endpoints[target] = {
            "base_mse": float(by_family_base[:, index].mean()),
            "augmented_mse": float(by_family_augmented[:, index].mean()),
            "status": status,
            "relative_improvement": number(effect[index]),
            "pointwise_95_interval": [float(lower), float(upper)] if status == "estimated" else None,
            "relative_improvement_by_fixed_fit": fit_effects,
            "relative_improvement_by_query_map": arm_effects,
        }
        if index < 3:
            endpoints[target]["material_positive_increment"] = bool(
                status == "estimated" and effect[index] >= 0.02 and lower > 0
                and all(value is not None and value > 0 for value in fit_effects.values()),
            )
    primary = endpoints[TARGETS[0]]["material_positive_increment"]
    proximal = endpoints[TARGETS[1]]["material_positive_increment"]
    bias = endpoints[TARGETS[2]]["material_positive_increment"]
    reference = None
    if np.isfinite(effect[0]):
        reference = reference_distribution(
            np.moveaxis(base_residual[..., 0], 2, 0),
            np.moveaxis(augmented[..., 0] - base[..., 0], 2, 0),
            folds, features[..., 1].mean(axis=(0, 1)), draws=reference_draws,
        )
    return {
        "families": targets.shape[2],
        "families_by_fold": [int(np.count_nonzero(folds == fold)) for fold in (0, 1)],
        "endpoints": endpoints,
        "primary_margin_increment": primary,
        "proximal_incidence_increment": proximal,
        "negative_control_letter_preference_increment": bias,
        "primary_and_proximal_pass_without_negative_control_pass": bool(
            primary and proximal and not bias and endpoints[TARGETS[2]]["status"] == "estimated",
        ),
        "primary_correspondence_reference_quantiles": reference,
    }
