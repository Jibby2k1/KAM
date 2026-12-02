"""Pure Social IQa score aggregation for owner-local grading."""

from math import isfinite

import numpy as np


ROWS = 1954
DRAWS = 8192
BOOTSTRAP_SEED = 348219
ADAPTER_SEEDS = (731201, 731211, 731221)
PAIRS = ((1, 2), (3, 4), (5, 6))
CONTINUATION = ("full", "hide-context")
PERMUTATIONS = ("012", "021", "102", "120", "201", "210")
LETTER_MODES = tuple("letter-" + order for order in PERMUTATIONS)
MODES = CONTINUATION + LETTER_MODES
SCORES_PER_ROW = 12
CLASSES = (0, 1, 2)
NORMALIZATIONS = ("raw", "character", "token")
FLOAT32_MAX = float(np.finfo(np.float32).max)
PRACTICAL_GAIN = 0.02
STUDY = "kam-e350-social-iqa-matched-reader-metrics-v1"


def require(condition, name):
    if not condition:
        raise ValueError(name)


def finite_number(value):
    try:
        return type(value) in (int, float) and isfinite(value) and abs(value) <= FLOAT32_MAX
    except OverflowError:
        return False


def coordinates(n):
    for ordinal in range(n):
        for mode in MODES:
            for solution in CLASSES if mode in CONTINUATION else (-1,):
                yield ordinal, mode, solution


def metadata(labels, context_groups, expected_chars, expected_target_tokens, n):
    require(type(labels) is list and len(labels) == n
            and all(type(y) is int and y in CLASSES for y in labels),
            "invalid_Social_IQa_original_gold_classes")
    require(type(context_groups) is list and len(context_groups) == n
            and all(type(group) is int or (type(group) is str and group.strip())
                    for group in context_groups),
            "invalid_Social_IQa_context_equivalence_ids")

    def widths(rows):
        return type(rows) is list and len(rows) == n and all(
            type(row) in (list, tuple) and len(row) == 3
            and all(type(v) is int and 0 < v <= 8192 for v in row) for row in rows)

    require(widths(expected_chars)
            and type(expected_target_tokens) is dict and set(expected_target_tokens) == set(CONTINUATION)
            and all(widths(expected_target_tokens[mode]) for mode in CONTINUATION),
            "invalid_Social_IQa_expected_continuation_geometry")
    # First ordinal of each equivalence class determines its bootstrap index.
    names = {}
    group_ids = np.asarray([names.setdefault(group, len(names)) for group in context_groups],
                           dtype=np.int64)
    return (np.asarray(labels, dtype=np.int64), group_ids,
            np.asarray(expected_chars, dtype=np.float64),
            {k: np.asarray(v, dtype=np.float64) for k, v in expected_target_tokens.items()})


def parse_rows(wire, n, chars, counts):
    require(type(wire) is list and len(wire) == n * SCORES_PER_ROW,
            "Social_IQa_score_row_count_changed")
    values = {mode: np.empty((n, 3), dtype=np.float64) for mode in MODES}
    for row, key in zip(wire, coordinates(n), strict=True):
        ordinal, mode, solution = key
        require(type(row) is dict and type(row.get("ordinal")) is int
                and type(row.get("solution")) is int
                and (row["ordinal"], row.get("mode"), row["solution"]) == key,
                "Social_IQa_score_coordinate_changed")
        if mode in CONTINUATION:
            require(set(row) == {"ordinal", "mode", "solution", "chars", "target_tokens", "logprob_sum"}
                    and type(row["chars"]) is int and row["chars"] == chars[ordinal, solution]
                    and type(row["target_tokens"]) is int
                    and row["target_tokens"] == counts[mode][ordinal, solution]
                    and finite_number(row["logprob_sum"]) and row["logprob_sum"] <= 0,
                    "Social_IQa_continuation_score_or_geometry_changed")
            values[mode][ordinal, solution] = row["logprob_sum"]
        else:
            require(set(row) == {"ordinal", "mode", "solution", "logits"}
                    and type(row["logits"]) is list and len(row["logits"]) == 3
                    and all(map(finite_number, row["logits"])),
                    "Social_IQa_invalid_letter_choice_logits")
            values[mode][ordinal] = row["logits"]
    return values


def decision(scores, labels):
    peak = np.max(scores, axis=1, keepdims=True)
    ties = np.sum(scores == peak, axis=1) > 1
    winner = np.argmax(scores, axis=1)
    canonical = winner == labels
    return {"canonical": canonical, "strict": canonical & ~ties, "ties": ties, "winner": winner}


def nll(scores, labels):
    centered = scores - np.max(scores, axis=1, keepdims=True)
    gold = centered[np.arange(len(labels)), labels]
    loss = np.log(np.exp(centered).sum(axis=1)) - gold
    require(np.isfinite(loss).all() and (loss >= 0).all(), "Social_IQa_three_choice_NLL_invalid")
    return loss


def letters(raw, labels):
    per_order = {}
    aligned_and_centered = []
    for order, mode in zip(PERMUTATIONS, LETTER_MODES, strict=True):
        displayed_to_original = tuple(map(int, order))
        inverse = np.argsort(displayed_to_original)
        displayed = raw[mode]
        aligned = displayed[:, inverse]
        # This common per-view shift preserves the mathematical pooled choice and NLL.
        # Center before pooling so independent additive offsets cannot erase a finite margin.
        aligned_and_centered.append(aligned - np.max(aligned, axis=1, keepdims=True))
        readout = decision(aligned, labels)
        displayed_first = np.take(displayed_to_original, np.argmax(displayed, axis=1))
        per_order[order] = {**readout, "nll": nll(aligned, labels),
                            "displayed_earliest": displayed_first == labels}

    joint = np.logical_and.reduce([x["strict"] for x in per_order.values()])
    mean_logits = np.mean(np.stack(aligned_and_centered, axis=0), axis=0)
    pooled = {**decision(mean_logits, labels), "nll": nll(mean_logits, labels)}
    return {"pooled": pooled, "orders": per_order, "all_six_strict": joint}


def score_reader(raw, labels, chars, counts):
    continuation = {}
    for mode in CONTINUATION:
        values = {"raw": raw[mode], "character": raw[mode] / chars, "token": raw[mode] / counts[mode]}
        continuation[mode] = {norm: decision(values[norm], labels) for norm in NORMALIZATIONS}
        continuation[mode]["option_nll"] = nll(raw[mode], labels)
    controls = {
        "full_minus_hide_context_raw_accuracy": continuation["full"]["raw"]["canonical"].astype(np.int8)
        - continuation["hide-context"]["raw"]["canonical"],
        "full_minus_hide_context_raw_strict_accuracy": continuation["full"]["raw"]["strict"].astype(np.int8)
        - continuation["hide-context"]["raw"]["strict"],
        "full_minus_hide_context_option_nll":
            continuation["full"]["option_nll"] - continuation["hide-context"]["option_nll"],
    }
    return {"continuation": continuation, "context_control": controls, "letter": letters(raw, labels)}


def candidate_report(readout):
    canonical, strict, ties = (readout[k] for k in ("canonical", "strict", "ties"))
    return {"accuracy": float(canonical.mean()), "correct": int(canonical.sum()),
            "strict_accuracy": float(strict.mean()), "strict_correct": int(strict.sum()),
            "ties": int(ties.sum())}


def reader_report(record):
    cont = {}
    for mode in CONTINUATION:
        data = record["continuation"][mode]
        cont[mode] = {norm: candidate_report(data[norm]) for norm in NORMALIZATIONS}
        cont[mode]["raw_option_nll"] = float(data["option_nll"].mean())
    letter = record["letter"]
    orders = {
        order: {**candidate_report(view), "conditional_nll": float(view["nll"].mean()),
                "displayed_earliest_accuracy_sensitivity": float(view["displayed_earliest"].mean())}
        for order, view in letter["orders"].items()
    }
    worst = min(o["accuracy"] for o in orders.values())
    worst_strict = min(o["strict_accuracy"] for o in orders.values())
    return {
        "continuation": cont,
        "context_control": {k: float(v.mean()) for k, v in record["context_control"].items()},
        "alphabetic": {
            "pooled": {**candidate_report(letter["pooled"]),
                       "conditional_nll": float(letter["pooled"]["nll"].mean())},
            "orders_display_to_original": orders,
            "worst_order_accuracy": worst,
            "worst_accuracy_orders": [order for order in PERMUTATIONS if orders[order]["accuracy"] == worst],
            "worst_order_strict_accuracy": worst_strict,
            "worst_strict_accuracy_orders":
                [order for order in PERMUTATIONS if orders[order]["strict_accuracy"] == worst_strict],
            "all_six_strict_accuracy": float(letter["all_six_strict"].mean()),
            "all_six_strict_correct": int(letter["all_six_strict"].sum()),
        },
    }


def flat_rows(record):
    metrics = {}
    for mode in CONTINUATION:
        data = record["continuation"][mode]
        for norm in NORMALIZATIONS:
            for name in ("canonical", "strict"):
                metrics[f"{mode}/{norm}/{name}_accuracy"] = data[norm][name]
        metrics[f"{mode}/raw/option_nll"] = data["option_nll"]
    metrics.update(record["context_control"])
    letter = record["letter"]
    metrics.update({
        "letter/pooled/canonical_accuracy": letter["pooled"]["canonical"],
        "letter/pooled/strict_accuracy": letter["pooled"]["strict"],
        "letter/pooled/conditional_nll": letter["pooled"]["nll"],
        "letter/all_six/strict_accuracy": letter["all_six_strict"],
    })
    for order in PERMUTATIONS:
        metrics[f"letter/{order}/canonical_accuracy"] = letter["orders"][order]["canonical"]
        metrics[f"letter/{order}/strict_accuracy"] = letter["orders"][order]["strict"]
    return metrics


def cluster_intervals(per_row, ids, draws, *, selections=None):
    """Paired micro-score cluster bootstrap, with a fixed-N sensitivity."""
    n, m = per_row.shape
    groups = int(ids.max()) + 1
    grouped_sums = np.zeros((groups, m), dtype=np.float64)
    np.add.at(grouped_sums, ids, per_row)
    sizes = np.bincount(ids)
    micro = np.empty((draws, m), dtype=np.float64)
    fixed = np.empty((draws, m), dtype=np.float64)
    # This callable is also used by the independent enumerated fixture.
    if selections is not None:
        require(type(selections) is np.ndarray and selections.shape == (draws, groups)
                and selections.dtype.kind in "iu" and np.all((0 <= selections) & (selections < groups)),
                "invalid_generated_Social_IQa_bootstrap_picks")
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    for start in range(0, draws, 128):
        stop = min(draws, start + 128)
        picked = (rng.integers(0, groups, size=(stop - start, groups))
                  if selections is None else selections[start:stop])
        frequency = np.stack([np.bincount(p, minlength=groups) for p in picked])
        numerators = frequency @ grouped_sums
        sampled_rows = frequency @ sizes
        require(np.all(sampled_rows > 0), "empty_Social_IQa_context_bootstrap_draw")
        micro[start:stop] = numerators / sampled_rows[:, None]
        fixed[start:stop] = numerators / n
    require(np.isfinite(micro).all() and np.isfinite(fixed).all(),
            "nonfinite_Social_IQa_bootstrap_draw")
    return tuple(np.quantile(a, (.025, .975), axis=0, method="linear").T for a in (micro, fixed))


def paired_contrasts(records, ids, draws, *, selections=None):
    metrics = [flat_rows(r) for r in records]
    keys = tuple(metrics[0])
    matrix = [np.column_stack([r[k] for k in keys]).astype(np.float64) for r in metrics]
    effects = np.stack([matrix[k] - matrix[d] for k, d in PAIRS], axis=1)
    kam = np.stack([matrix[k] for k, _ in PAIRS], axis=1)
    dot = np.stack([matrix[d] for _, d in PAIRS], axis=1)
    primary_index = keys.index("full/raw/canonical_accuracy")
    marginal = np.column_stack((
        (kam[:, :, primary_index] - matrix[0][:, primary_index, None]).mean(axis=1),
        (dot[:, :, primary_index] - matrix[0][:, primary_index, None]).mean(axis=1),
    ))
    conditional = np.column_stack((effects.mean(axis=1), marginal))
    intervals, fixed_n = cluster_intervals(conditional, ids, draws, selections=selections)
    actual = effects.mean(axis=0)
    paired = {name: {
        "point_KAM_minus_dot": float(actual[:, ix].mean()),
        "by_seed_KAM_minus_dot": {str(seed): float(actual[i, ix])
                                  for i, seed in enumerate(ADAPTER_SEEDS)},
        "fixed_seed_paired_context_interval_95": intervals[ix].tolist(),
        "fixed_observed_N_denominator_sensitivity_interval_95": fixed_n[ix].tolist(),
    } for ix, name in enumerate(keys)}
    untouched = {}
    for j, (name, adapter) in enumerate((("KAM", kam), ("dot", dot))):
        contrasts = adapter[:, :, primary_index] - matrix[0][:, primary_index, None]
        untouched[name + "_minus_untouched"] = {
            "point": float(contrasts.mean()),
            "by_seed": {str(seed): float(contrasts[:, i].mean()) for i, seed in enumerate(ADAPTER_SEEDS)},
            "fixed_seed_paired_context_interval_95": intervals[len(keys) + j].tolist(),
            "fixed_observed_N_denominator_sensitivity_interval_95": fixed_n[len(keys) + j].tolist(),
        }
    return paired, untouched


def mean_readers(reports, picked):
    """Mean of per-reader metrics, with explicit handling of categorical order minima."""
    def collapse(values):
        item = values[0]
        if type(item) is dict:
            return {k: collapse([v[k] for v in values]) for k in item
                    if not k.endswith("_orders")}
        require(type(item) in (int, float), "unexpected_Social_IQa_aggregate_metric_shape")
        return sum(values) / len(values)

    return collapse([reports[i] for i in picked])


def _aggregate(score_rows, labels, context_groups, expected_chars, expected_target_tokens, *,
               n, draws, selections=None):
    require(type(score_rows) in (tuple, list) and len(score_rows) == 7,
            "Social_IQa_requires_exact_seven_ordered_model_slots")
    require(type(n) is int and n > 0 and type(draws) is int and draws > 0,
            "invalid_Social_IQa_estimator_shape")
    y, ids, chars, counts = metadata(labels, context_groups, expected_chars, expected_target_tokens, n)
    records = [score_reader(parse_rows(wire, n, chars, counts), y, chars, counts) for wire in score_rows]
    reports = [reader_report(record) for record in records]
    contrasts, untouched_comparisons = paired_contrasts(records, ids, draws, selections=selections)
    primary = contrasts["full/raw/canonical_accuracy"]
    point = primary["point_KAM_minus_dot"]
    lower, upper = primary["fixed_seed_paired_context_interval_95"]
    wins = sum(x > 0 for x in primary["by_seed_KAM_minus_dot"].values())
    good = [int(r["continuation"]["full"]["raw"]["canonical"].sum()) for r in records]
    net_wins = sum(good[k] - good[d] for k, d in PAIRS)
    point_pass = 100 * net_wins >= 2 * len(PAIRS) * n
    passes = point_pass and lower > 0 and wins >= 2
    disposition = ("practically_supported_KAM_gain" if passes else
                   "registered_useful_gain_excluded_by_upper_interval" if upper < PRACTICAL_GAIN else
                   "registered_useful_gain_unresolved")
    means = {"KAM": mean_readers(reports, [k for k, _ in PAIRS]),
             "dot": mean_readers(reports, [d for _, d in PAIRS])}
    primary_kam, primary_dot = (means[key]["continuation"]["full"]["raw"]["accuracy"]
                                for key in ("KAM", "dot"))
    require(abs(primary_kam - primary_dot - point) <= 1e-12, "Social_IQa_primary_pairing_changed")
    group_sizes = np.bincount(ids)
    require(int(group_sizes.sum()) == n and np.all(group_sizes > 0), "Social_IQa_context_partition_changed")
    return {
        "study": STUDY, "native_validation_rows": n, "scores_per_reader": n * SCORES_PER_ROW,
        "canonical_tie_picks_earliest_original_option": True,
        "official_class_counts_original_0_to_2": np.bincount(y, minlength=3).tolist(),
        "first_original_option_accuracy": float((y == 0).mean()), "uniform_blind_expected_accuracy": 1 / 3,
        "slot_order": {"untouched": 0, "paired_seeds_KAM_then_dot":
                       [{"seed": s, "slots": list(p)} for s, p in zip(ADAPTER_SEEDS, PAIRS, strict=True)]},
        "primary_raw_continuation_accuracy": {
            "untouched": reports[0]["continuation"]["full"]["raw"]["accuracy"],
            "KAM_mean": primary_kam, "dot_mean": primary_dot, "denominator": n,
            "paired_KAM_minus_dot": primary, "primary_untouched_comparisons": untouched_comparisons,
            "practically_supported_KAM_gain": passes, "positive_seed_pairs": wins,
            "min_practical_point_gain": PRACTICAL_GAIN, "point_gain_gate_pass": point_pass,
            "strict_positive_lower_interval_gate_pass": lower > 0,
            "minimum_positive_seed_pairs": 2, "disposition": disposition,
        },
        "per_reader_in_slot_order": reports, "three_seed_model_means": means,
        "paired_KAM_minus_dot_by_metric": contrasts,
        "context_cluster_uncertainty": {
            "components": len(group_sizes), "max_component_rows": int(group_sizes.max()),
            "rows": n, "draws": draws, "PCG64_seed": BOOTSTRAP_SEED,
            "micro_point_denominator": "fixed_observed_native_row_count",
            "primary_draw_denominator": "number_of_rows_in_resampled_components_with_multiplicity",
            "sensitivity_draw_denominator": "fixed_observed_native_row_count",
            "whole_context_components_resampled": True, "trained_seed_pairs_fixed_equal_weight": True,
            "same_context_multiplicities_shared_across_readers_and_metrics": True,
            "variable_resampled_component_row_counts": bool(group_sizes.min() != group_sizes.max()),
        },
        "semantic_scope": {"alphabetic_metric": "aligned logits pooled across six display layouts",
                           "context_control": "changes prompt text and positions; full minus hide-context",
                           "raw_predictions_labels_or_group_members_emitted": False},
    }


def aggregate(score_rows, labels, context_groups, expected_chars, expected_target_tokens):
    """Grade the complete owner-authenticated 1,954-row assessment cohort."""
    return _aggregate(score_rows, labels, context_groups, expected_chars, expected_target_tokens,
                      n=ROWS, draws=DRAWS)
