"""Pure TimeDial two-best scoring and fixed-reader component inference."""

from collections import Counter
from itertools import combinations_with_replacement

import numpy as np

STUDY = "kam-e389-timedial-native-challenge-v1"
QUESTIONS = 1104
SEEDS = (731201, 731211, 731221)
SLOTS = ("0-untouched-pretrained", *(f"{seed}-lower_lr_kl05-{arm}" for seed in SEEDS for arm in ("kam", "dot")))
PAIRS = ((1, 2), (3, 4), (5, 6))
MODES = ("full-native", "full-mirror", "hide-native", "hide-mirror")
EXTRA_VIEWS = ("full-pooled", "hide-pooled")
SHIFTS = ("full-both", "hide-both")
VIEWS = MODES + EXTRA_VIEWS + SHIFTS
MIRROR = (2, 3, 0, 1)
DRAWS = 20_000
BOOTSTRAP_SEED = 38917
RULES = (1, 2, 3)
RULE_PAIRS = tuple(combinations_with_replacement(RULES, 2))
WIDTHS = (64, 128, 256, 512, 1024, 2048)


def require(condition, code):
    if not condition:
        raise ValueError(code)


def realized_view(canonical, gold):
    """Gold is a bool option mask. Stable score sort resolves exact ties by lower canonical index."""
    ordered = np.argsort(-canonical, axis=-1, kind="stable")
    top2 = ordered[..., :2]
    truth = np.broadcast_to(gold, canonical.shape)
    hit_count = np.take_along_axis(truth, top2, axis=-1).sum(axis=-1, dtype=np.int8)
    sorted_scores = np.take_along_axis(canonical, ordered, axis=-1)
    boundary_tied = sorted_scores[..., 1] == sorted_scores[..., 2]
    any_tied = (sorted_scores[..., 1:] == sorted_scores[..., :-1]).any(axis=-1)
    selected = np.zeros(canonical.shape, dtype=np.bool_)
    np.put_along_axis(selected, top2, True, axis=-1)
    return {
        "accuracy": hit_count == 2, "hits": hit_count, "top2_boundary_tied": boundary_tied,
        "any_score_tied": any_tied, "selected": selected,
    }


def grouped_indices(groups):
    first_seen = {}
    return np.array([first_seen.setdefault(group, len(first_seen)) for group in groups], dtype=np.int64)


def summaries_for_resamples(numerators, weights, *, draws=DRAWS):
    """Every contrast uses a shared whole-component draw and its actual question denominator."""
    size = len(weights)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    probabilities = np.full(size, 1 / size, dtype=np.float64)
    products = []
    for low in range(0, draws, 128):
        counts = rng.multinomial(size, probabilities, size=min(draws - low, 128))
        denominator = counts @ weights
        products.append((counts.astype(np.float64) @ numerators) / denominator[:, None])
    return np.concatenate(products, axis=0)


def accumulation(contributions, groups):
    ids = grouped_indices(groups)
    weights = np.bincount(ids)
    by_group = np.zeros((len(weights), contributions.shape[1]), dtype=np.float64)
    np.add.at(by_group, ids, contributions)
    return by_group, weights


def author_metric(view, model, rows):
    count = int(rows.sum())
    correct = int(np.count_nonzero(view["accuracy"][model, rows]))
    boundary_ties = int(np.count_nonzero(view["top2_boundary_tied"][model, rows]))
    return {
        "questions": count,
        "correct": correct,
        "accuracy": correct / count if count else None,
        "top2_overlap_f1": float(view["hits"][model, rows].sum()) / (2 * count) if count else None,
        "top2_boundary_ties": boundary_ties,
        "any_score_ties": int(np.count_nonzero(view["any_score_tied"][model, rows])),
        "correct_without_boundary_tie": int(np.count_nonzero(
            view["accuracy"][model, rows] & ~view["top2_boundary_tied"][model, rows]
        )),
    }


def rule_metrics(view, model, negative):
    selected = view["selected"][model]
    by_rule = {}
    for rule in (0, *RULES):
        mask = negative == rule
        available = int(mask.sum())
        false_pick = int(np.count_nonzero(selected & mask))
        by_rule[str(rule) if rule else "unknown"] = {
            "native_negative_options": available, "false_selections": false_pick,
            "false_selection_fraction": false_pick / available if available else None,
        }
    sorted_pair = np.sort(negative, axis=1)[:, -2:]
    by_pair = {}
    for pair in RULE_PAIRS:
        mask = (sorted_pair == pair).all(axis=1)
        by_pair[f"{pair[0]}-{pair[1]}"] = author_metric(view, model, mask)
    return {"by_distractor_rule": by_rule, "by_unordered_rule_pair": by_pair,
            "questions_with_unknown_negative_rule": int((negative == 0).any(axis=1).sum())}


def contrasts(accuracy, groups, *, draws=DRAWS):
    # All effects are signed positive for KAM relative to dot or full relative to hidden.
    paired = {
        view: np.stack([accuracy[view][kam].astype(np.int8) - accuracy[view][dot]
                        for kam, dot in PAIRS], axis=1)
        for view in VIEWS
    }
    gaps = (("native", "full-native", "hide-native"), ("mirror", "full-mirror", "hide-mirror"),
            ("pooled", "full-pooled", "hide-pooled"), ("both", "full-both", "hide-both"))
    by_model = {}
    for tag, full, hidden in gaps:
        paired[f"visibility-interaction-{tag}"] = paired[full] - paired[hidden]
        by_model[tag] = accuracy[full].astype(np.int8) - accuracy[hidden]

    kinds = list(paired)
    columns = [array.sum(axis=1, dtype=np.int64) for array in paired.values()]
    for values in by_model.values():
        columns.extend(values)
    problem = np.stack(columns, axis=1)
    by_group, weights = accumulation(problem, groups)
    # Sum integer correctness contributions before scaling. A zero contrast stays
    # exactly zero even when the three seed contributions cancel.
    scales = np.ones(problem.shape[1], dtype=np.float64)
    scales[:len(kinds)] = len(SEEDS)
    distributions = summaries_for_resamples(by_group, weights, draws=draws) / scales
    bounds = np.quantile(distributions, [.025, .975], axis=0, method="linear").T
    points = problem.mean(axis=0) / scales
    paired_rows = {}
    n = len(groups)
    for index, name in enumerate(kinds):
        differences = paired[name].sum(axis=0, dtype=np.int64)
        signs = int(np.count_nonzero(differences > 0))
        raw_sum = int(differences.sum())
        practical = 50 * raw_sum >= n * len(SEEDS)
        paired_rows[name] = {
            "paired_accuracy_difference": raw_sum / (n * len(SEEDS)),
            "paired_95_interval": bounds[index].tolist(),
            "per_seed": dict(zip(map(str, SEEDS), (differences / n).tolist(), strict=True)),
            "positive_seeds": signs, "at_least_plus_2_points": practical,
            "lower_above_zero": bool(bounds[index, 0] > 0),
            "at_least_two_favorable_seed_pairs": signs >= 2,
        }
    full_minus_hide = {}
    for index, tag in enumerate(by_model):
        base = len(kinds) + index * len(SLOTS)
        full_minus_hide[tag] = {
            model: {"paired_accuracy_difference": float(points[base + slot]),
                    "paired_95_interval": bounds[base + slot].tolist()}
            for slot, model in enumerate(SLOTS)
        }
    return paired_rows, full_minus_hide, weights


def aggregate(logits, key_rows, *, n=QUESTIONS, draws=DRAWS):
    logits = np.asarray(logits, dtype=np.float64)
    require(logits.shape == (len(SLOTS), n, len(MODES), 4) and np.isfinite(logits).all(), "invalid_TimeDial_score_tensor")
    require(len(key_rows) == n and n > 0, "invalid_TimeDial_gold_denominator")
    group_keys = [row["component"] for row in key_rows]
    original_group_keys = [row["original_component"] for row in key_rows]
    gold = np.zeros((n, 4), dtype=np.bool_)
    for index, row in enumerate(key_rows):
        gold[index, row["gold"]] = True
    require((gold.sum(axis=1) == 2).all(), "invalid_TimeDial_gold_cardinality")
    negative = np.asarray([[(-1 if r is None else r) for r in row["negative_rules"]] for row in key_rows], dtype=np.int8)
    require(negative.shape == gold.shape and np.array_equal(negative == -1, gold), "misaligned_TimeDial_distractor_rules")
    duplicates = np.array([row["duplicate_literals"] for row in key_rows], dtype=np.bool_)

    canonical = {name: logits[:, :, index] for index, name in enumerate(MODES)}
    for mirrored in ("full-mirror", "hide-mirror"):
        canonical[mirrored] = canonical[mirrored][..., list(MIRROR)]
    for tag in ("full", "hide"):
        # Average raw logit in float64 after canonical realignment, before sorting.
        canonical[f"{tag}-pooled"] = .5 * canonical[f"{tag}-native"] + .5 * canonical[f"{tag}-mirror"]
    views = {name: realized_view(canonical[name], gold) for name in MODES + EXTRA_VIEWS}
    accuracy = {name: row["accuracy"] for name, row in views.items()}
    strict_without_tie = {}
    for tag in ("full", "hide"):
        first, second = views[f"{tag}-native"], views[f"{tag}-mirror"]
        accuracy[f"{tag}-both"] = first["accuracy"] & second["accuracy"]
        strict_without_tie[tag] = accuracy[f"{tag}-both"] & ~first["top2_boundary_tied"] & ~second["top2_boundary_tied"]
    by_model = {}
    all_rows = np.ones(n, dtype=np.bool_)
    for model, slot in enumerate(SLOTS):
        cells = {
            name: author_metric(view, model, all_rows) | rule_metrics(view, model, negative)
            for name, view in views.items()
        }
        board = {}
        for tag in ("full", "hide"):
            count = int(accuracy[f"{tag}-both"][model].sum())
            board[tag] = {"both_canonically_correct": count, "accuracy": count / n,
                          "both_correct_without_either_boundary_tie": int(strict_without_tie[tag][model].sum())}
        by_model[slot] = {
            "views": cells, "both_layouts": board,
            "full_native_literal_collision_sensitivity": {
                "literal_collision": author_metric(views["full-native"], model, duplicates),
                "no_literal_collision": author_metric(views["full-native"], model, ~duplicates),
            },
        }

    architecture_absolute_means = {}
    for name, slots in (("untouched", (0,)), ("KAM", tuple(pair[0] for pair in PAIRS)),
                        ("dot", tuple(pair[1] for pair in PAIRS))):
        architecture_absolute_means[name] = {
            view: float(accuracy[view][list(slots)].sum()) / (n * len(slots)) for view in VIEWS
        }

    paired, context, group_sizes = contrasts(accuracy, group_keys, draws=draws)
    primary = paired["full-native"]
    interaction = paired["visibility-interaction-native"]
    primary_positive = all(primary[key] for key in ("at_least_plus_2_points", "lower_above_zero",
                                                     "at_least_two_favorable_seed_pairs"))
    return {
        "questions": n, "source_proxy_components": len(group_sizes),
        "maximum_source_proxy_component_size": int(group_sizes.max()),
        "source_proxy_size_histogram": dict(sorted(Counter(map(int, group_sizes)).items())),
        "reconstructed_dialogue_components": len(set(original_group_keys)),
        "questions_with_duplicate_choice_literals": int(duplicates.sum()),
        "models": by_model,
        "equal_fixed_seed_absolute_accuracy": architecture_absolute_means,
        "equal_seed_paired_KAM_minus_dot": paired,
        "paired_full_minus_hide": context,
        "decision": {
            "primary_full_native_passes": primary_positive,
            "secondary_native_context_interaction_at_least_plus_2_points": interaction["at_least_plus_2_points"],
            "primary_plus_practical_context_interaction": primary_positive and interaction["at_least_plus_2_points"],
        },
        "bootstrap": {"draws": draws, "seed": BOOTSTRAP_SEED, "generator": "numpy PCG64 multinomial",
                      "unit": "whole connected source proxy component with actual question count per draw",
                      "weighting": "question-weighted within each fixed checkpoint, then equal three paired seed means",
                      "conditional_on_frozen_readers": True},
    }
