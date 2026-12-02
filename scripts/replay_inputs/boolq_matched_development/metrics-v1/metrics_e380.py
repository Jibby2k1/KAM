"""Pure E380 BoolQ metrics. The caller authenticates and orders inputs first."""
from math import isfinite, sqrt

import numpy as np


MODES = ("full", "title-only", "question-only")
SEEDS = (731201, 731211, 731221)
MODELS = ("0-untouched-pretrained",) + tuple(
    f"{seed}-lower_lr_kl05-{family}" for seed in SEEDS for family in ("kam", "dot")
)
KAM_SLOTS = (1, 3, 5)
DOT_SLOTS = (2, 4, 6)
NOMINAL_ROWS = 3270
DRAWS, BOOTSTRAP_SEED = 8192, 380129
PRACTICAL_GAIN_DENOMINATOR = 50
CONTRASTS = (
    "kam_minus_dot_full",
    "kam_minus_dot_title_only",
    "kam_minus_dot_question_only",
    "full_minus_title_only_interaction",
    "full_minus_question_only_interaction",
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def grouped_inputs(scores, labels, groups):
    require(type(scores) is np.ndarray and scores.ndim == 4
            and scores.shape[:2] == (len(MODELS), len(MODES))
            and scores.shape[2] > 0 and scores.shape[-1] == 2
            and scores.dtype.kind == "f", "E380_ordered_floating_scores_shape")
    n = scores.shape[2]
    labels = np.asarray(labels)
    require(labels.ndim == 1 and len(labels) == n and labels.dtype.kind == "b",
            "E380_author_labels_must_be_aligned_booleans")
    original_groups = np.asarray(groups)
    require(original_groups.ndim == 1 and len(original_groups) == n and original_groups.dtype.kind in ("i", "u")
            and all(isinstance(g, (int, np.integer)) and not isinstance(g, (bool, np.bool_)) for g in groups)
            and np.all(original_groups >= 0), "E380_aligned_component_ids_must_be_nonnegative_integers")
    values = scores.astype(np.float64, copy=False)
    require(np.isfinite(values).all(), "E380_nonfinite_scores")
    _, inverse, counts = np.unique(original_groups, return_inverse=True, return_counts=True)
    return values, labels, inverse, counts


def roc_auc_with_tied_ranks(margin, yes):
    positives = int(np.count_nonzero(yes))
    negatives = len(yes) - positives
    if not positives or not negatives:
        return None
    order = np.argsort(margin, kind="stable")
    sorted_scores, sorted_yes = margin[order], yes[order].astype(np.int64)
    changes = np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1
    starts = np.concatenate((np.zeros(1, dtype=np.int64), changes))
    sizes = np.diff(np.concatenate((starts, np.array([len(margin)], dtype=np.int64))))
    yes_counts = np.add.reduceat(sorted_yes, starts)
    no_counts = sizes - yes_counts
    preceding_no = np.cumsum(no_counts) - no_counts
    # Twice the favorable ordered pairs credits an exact tied pair with half.
    favorable_twice = int(np.dot(yes_counts, 2 * preceding_no + no_counts))
    return favorable_twice / (2 * positives * negatives)


def one_mode(margin, predicted_yes, ties, correct, yes):
    n = len(yes)
    true_yes = int(np.count_nonzero(yes))
    true_no = n - true_yes
    tp = int(np.count_nonzero(yes & predicted_yes))
    fp = int(np.count_nonzero(~yes & predicted_yes))
    fn, tn = true_yes - tp, true_no - fp
    correct_count = int(np.count_nonzero(correct))
    require(correct_count == tp + tn, "E380_confusion_and_correctness_mismatch")
    recall_yes = tp / true_yes if true_yes else None
    recall_no = tn / true_no if true_no else None
    balanced = (recall_yes + recall_no) / 2 if true_yes and true_no else None
    f1 = lambda num, den: num / den if den else 0.0
    mcc_denominator = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = (tp * tn - fp * fn) / sqrt(mcc_denominator) if mcc_denominator else 0.0
    sign = np.where(yes, 1.0, -1.0)
    signed = margin * sign
    logistic = np.exp(-np.abs(margin))
    probability_yes = np.where(margin >= 0, 1.0 / (1.0 + logistic), logistic / (1.0 + logistic))
    nll = float(np.sum(np.logaddexp(0.0, -signed) / n, dtype=np.float64))
    brier = float(np.square(probability_yes - yes).mean(dtype=np.float64))
    # Divide terms before summing to avoid overflow on large valid logits.
    mean_margin = float(np.sum(signed / n, dtype=np.float64))
    require(all(isfinite(v) for v in (nll, brier, mean_margin)), "E380_nonfinite_binary_metric")
    tie_count = int(np.count_nonzero(ties))
    return {
        "rows": n, "author_yes_rows": true_yes, "author_no_rows": true_no,
        "correct": correct_count, "accuracy": correct_count / n,
        "predicted_yes": tp + fp, "predicted_no": tn + fn,
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "balanced_accuracy": balanced, "yes_recall": recall_yes, "no_recall": recall_no,
        "yes_f1": f1(2 * tp, 2 * tp + fp + fn),
        "no_f1": f1(2 * tn, 2 * tn + fp + fn),
        "mcc": mcc,
        "auroc": roc_auc_with_tied_ranks(margin, yes),
        "binary_nll_nats": nll, "brier": brier, "mean_signed_margin": mean_margin,
        "exact_ties": tie_count, "exact_tie_rate": tie_count / n,
    }


def row_effects(correct):
    k = correct[np.array(KAM_SLOTS), :, :].astype(np.int8)
    d = correct[np.array(DOT_SLOTS), :, :].astype(np.int8)
    as_modes = (k - d).transpose(1, 0, 2)
    return np.concatenate((as_modes, (as_modes[0] - as_modes[1])[None, ...],
                           (as_modes[0] - as_modes[2])[None, ...]), axis=0)


def aggregate_bootstrap(effects, inverse, sizes):
    n_effects, n_seeds, n = effects.shape
    require((n_effects, n_seeds) == (len(CONTRASTS), len(SEEDS))
            and len(inverse) == n and int(np.sum(sizes)) == n
            and np.all(sizes > 0), "E380_invalid_grouped_effect_geometry")
    n_components = len(sizes)
    grouped = np.zeros((n_effects * n_seeds, n_components), dtype=np.int64)
    np.add.at(grouped, (slice(None), inverse), effects.reshape(-1, n))
    point_counts = grouped.reshape(n_effects, n_seeds, n_components).sum(axis=-1)
    random = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    # All draws use the same source groups in all modes/readers. Chunking
    # changes temporary memory only, preserving the PCG64 draws and ordering.
    ratios = np.empty((n_effects, DRAWS), dtype=np.float64)
    per_seed_ratios = np.empty((n_effects, n_seeds, DRAWS), dtype=np.float64)
    denominators = np.empty(DRAWS, dtype=np.int64)
    chunk = 64
    for first in range(0, DRAWS, chunk):
        last = min(first + chunk, DRAWS)
        indices = random.integers(0, n_components, size=(last - first, n_components), dtype=np.int64)
        count = sizes[indices].sum(axis=1, dtype=np.int64)
        sums = grouped[:, indices].sum(axis=-1, dtype=np.int64).reshape(n_effects, n_seeds, last-first)
        require(np.all(count > 0), "E380_resampled_component_row_count_vanished")
        denominators[first:last] = count
        per_seed_ratios[:, :, first:last] = sums / count
        ratios[:, first:last] = sums.sum(axis=1, dtype=np.int64) / (count * n_seeds)

    confidence = np.quantile(ratios, (0.025, 0.975), axis=-1, method="linear")
    per_seed_confidence = np.quantile(per_seed_ratios, (0.025, 0.975), axis=-1, method="linear")
    pairs = {}
    for i, name in enumerate(CONTRASTS):
        numerator = int(point_counts[i].sum())
        paired_units_denominator = n_seeds * n
        pairs[name] = {
            "effect": numerator / paired_units_denominator,
            "paired_component_interval_95": confidence[:, i].tolist(),
            "correctness_numerator_sum_across_seed_pairs": numerator,
            "equal_seed_pair_denominator": paired_units_denominator,
            "source_rows_per_seed_pair": n,
            "per_seed": {
                str(seed): {"effect": int(point_counts[i, s]) / n,
                            "correctness_numerator": int(point_counts[i, s]),
                            "source_rows": n,
                            "paired_component_interval_95": per_seed_confidence[:, i, s].tolist()}
                for s, seed in enumerate(SEEDS)
            },
            "strictly_positive_seed_pairs": int(np.count_nonzero(point_counts[i] > 0)),
        }
    return pairs, denominators


def decision(contrast):
    practical = (contrast["correctness_numerator_sum_across_seed_pairs"] * PRACTICAL_GAIN_DENOMINATOR
                 >= contrast["equal_seed_pair_denominator"])
    positive_ci = contrast["paired_component_interval_95"][0] > 0
    seeds = contrast["strictly_positive_seed_pairs"] == len(SEEDS)
    return {"passes": bool(practical and positive_ci and seeds),
            "at_least_two_points": bool(practical),
            "paired_95_lower_strictly_positive": bool(positive_ci),
            "all_paired_seeds_strictly_positive": bool(seeds)}


def grade(scores, labels, groups):
    """Summarize ordered (reader, mode, source ordinal, yes/no logit) arrays.

    Any aligned positive number of rows is supported for generated checks.
    The sealed owner caller separately authenticates the exact 3,270-row
    native denominator, mode-major order and all model/score commitments.
    """
    values, yes, inverse, sizes = grouped_inputs(scores, labels, groups)
    n = len(yes)
    with np.errstate(over="ignore", invalid="ignore"):
        margin = values[..., 0] - values[..., 1]
    require(np.isfinite(margin).all(), "E380_nonfinite_yes_minus_no_logit_margin")
    predicted_yes = values[..., 0] > values[..., 1]
    ties = values[..., 0] == values[..., 1]
    correct = predicted_yes == yes
    readers = {}
    for slot, reader in enumerate(MODELS):
        seed = None if slot == 0 else SEEDS[(slot - 1) // 2]
        family = "untouched" if slot == 0 else "kam" if slot in KAM_SLOTS else "dot"
        readers[reader] = {"slot": slot, "family": family, "seed": seed, "modes": {
            mode: one_mode(margin[slot, j], predicted_yes[slot, j], ties[slot, j], correct[slot, j], yes)
            for j, mode in enumerate(MODES)
        }}
    pairs, sampled_rows = aggregate_bootstrap(row_effects(correct), inverse, sizes)
    yes_count = int(np.count_nonzero(yes))
    return {
        "rows": n, "author_yes_rows": yes_count, "author_no_rows": n - yes_count,
        "models": readers, "model_order": list(MODELS), "mode_order": list(MODES),
        "accuracy_contrasts": pairs,
        "decisions": {
            "full_accuracy_gain": decision(pairs["kam_minus_dot_full"]),
            "passage_specific_accuracy_advantage": decision(pairs["full_minus_title_only_interaction"]),
        },
        "bootstrap": {
            "draws": DRAWS, "rng": "PCG64", "seed": BOOTSTRAP_SEED,
            "components": len(sizes), "largest_component_rows": int(np.max(sizes)),
            "smallest_component_rows": int(np.min(sizes)),
            "components_sampled_per_draw": len(sizes),
            "resampled_row_count": {"min": int(np.min(sampled_rows)),
                                    "median": float(np.median(sampled_rows)),
                                    "max": int(np.max(sampled_rows))},
            "same_draw_across_seeds_models_and_modes": True,
            "uses_actual_resampled_row_denominator": True,
            "fixed_equally_weighted_training_seed_pairs": list(SEEDS),
            "two_sided_interval": "linear percentile .025 and .975",
        },
        "conventions": {
            "scores": "binary comparison of Yes then No logits",
            "author_true_target": "Yes",
            "exact_ties_predict": "No",
            "probability": "softmax restricted to Yes and No continuation tokens",
            "balanced_accuracy": "mean of yes and no recall, null if either true class is absent",
            "f1": "one-vs-rest per class with zero for empty F1 denominator",
            "mcc": "zero if its normalization denominator is empty",
            "auroc": "Yes is positive, ranks Yes minus No, exact score ties count half, null with one class",
            "binary_nll_units": "nats",
            "brier": "mean squared Yes probability error",
            "signed_margin": "Yes minus No logit difference times +1 for author Yes and -1 for author No",
            "interval_scope": "paired complete source components, fixed fitted seed pairs, original development edition",
            "unit_accuracy_and_accuracy_effect": "proportion, multiply by 100 for percentage points",
            "question_interaction_scope": "descriptive",
        },
    }
