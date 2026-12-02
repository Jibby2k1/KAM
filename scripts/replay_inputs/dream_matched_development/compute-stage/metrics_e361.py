"""Independent complete-denominator DREAM group and choice estimators."""
from itertools import permutations
from math import fsum

import numpy as np

from common_e361 import CHECKPOINTS, LETTER_MODES, SEEDS, coordinates, finite, require
from project_e361 import PLANS, QUESTIONS


PAIRS = ((1, 2), (3, 4), (5, 6))
DRAWS, SEED = 8192, 361103
EVEN = ("letter-012", "letter-120", "letter-201")
ODD = ("letter-021", "letter-102", "letter-210")
VIEWS = dict(zip(LETTER_MODES, permutations(range(3)), strict=True))


def groups_to_ids(groups, n):
    require(type(groups) is list and groups and all(type(group) is list and group and
            all(type(x) is int and 0 <= x < n for x in group) and sorted(set(group)) == group for group in groups),
            "DREAM-component-shape-is-invalid")
    require([x[0] for x in groups] == sorted(x[0] for x in groups),
            "DREAM-primary-component-order-changed")
    flat = [row for group in groups for row in group]
    require(sorted(flat) == list(range(n)), "DREAM-component-denominator-not-a-partition")
    ids = np.empty(n, dtype=np.int64)
    for k, rows in enumerate(groups):
        ids[rows] = k
    return ids


def quality(scores, answer):
    rows = np.arange(len(answer))
    best = np.argmax(scores, axis=-1)
    strongest = scores[rows, best]
    ties = (scores == strongest[:, None]).sum(axis=-1) > 1
    shifted = scores - strongest[:, None]
    nll = np.log(np.exp(shifted).sum(axis=-1)) - shifted[rows, answer]
    require(np.isfinite(nll).all(), "nonfinite-three-choice-NLL")
    return best, best == answer, (best == answer) & ~ties, ties, nll


def registered_labels(labels, n):
    require(type(labels) is list and len(labels) == n and all(type(i) is int and 0 <= i < 3 for i in labels),
            "complete-ordered-DREAM-author-choices-required")
    return np.asarray(labels, dtype=np.int64)


def ordinary_metrics(scoring, labels):
    n = len(labels)
    expected = coordinates("ordinary", n)
    require(type(scoring) is list and len(scoring) == len(expected), "DREAM-ordinary-score-roster-incomplete")
    values = {mode: np.empty((n, 3), dtype=np.float64) for mode in PLANS}
    tokens = {mode: np.empty((n, 3), dtype=np.int64) for mode in PLANS}
    chars = {mode: np.empty((n, 3), dtype=np.int64) for mode in PLANS}
    for row, (ordinal, mode, slot) in zip(scoring, expected, strict=True):
        require((row["ordinal"], row["mode"], row["solution"]) == (ordinal, mode, slot) and
                finite(row["logprob_sum"]) and row["logprob_sum"] <= 0 and
                type(row["target_tokens"]) is type(row["chars"]) is int and
                row["target_tokens"] > 0 and row["chars"] > 0, "DREAM-ordinary-score-shape-or-order-changed")
        values[mode][ordinal, slot] = row["logprob_sum"]
        tokens[mode][ordinal, slot] = row["target_tokens"]
        chars[mode][ordinal, slot] = row["chars"]
    require(np.array_equal(chars["full"], chars["hide-dialogue"]), "original-option-text-length-not-matched")
    metrics = {}
    for mode in PLANS:
        raw = values[mode]
        _, canonical, strict, ties, nll = quality(raw, labels)
        metrics.update({f"{mode}/accuracy": canonical.astype(np.float64), f"{mode}/strict_accuracy": strict.astype(float),
                        f"{mode}/ties": ties.astype(float), f"{mode}/option_nll": nll})
        for tag, divisor in (("token", tokens[mode]), ("character", chars[mode])):
            _, canon, tied_strict, _, _ = quality(raw / divisor, labels)
            metrics[f"{mode}/{tag}_normalized_accuracy"] = canon.astype(float)
            metrics[f"{mode}/{tag}_normalized_strict_accuracy"] = tied_strict.astype(float)
    metrics["visibility/full_minus_withheld_accuracy"] = metrics["full/accuracy"] - metrics["hide-dialogue/accuracy"]
    metrics["visibility/withheld_minus_full_nll"] = metrics["hide-dialogue/option_nll"] - metrics["full/option_nll"]
    return metrics


def paired_intervals(per_row, ids, draws, selections=None):
    require(type(draws) is int and draws > 0 and np.isfinite(per_row).all(), "DREAM-invalid-bootstrap-input")
    n, width = per_row.shape
    count = int(ids.max()) + 1
    sized = np.bincount(ids)
    sums = np.column_stack([np.bincount(ids, weights=per_row[:, col]) for col in range(width)])
    actual = np.empty((draws, width), dtype=np.float64)
    fixed = np.empty_like(actual)
    rng = np.random.Generator(np.random.PCG64(SEED))
    if selections is not None:
        require(type(selections) is np.ndarray and selections.shape == (draws, count) and
                selections.dtype.kind in "iu" and np.all((0 <= selections) & (selections < count)),
                "DREAM-test-bootstrap-index-changed")
    for start in range(0, draws, 128):
        stop = min(start + 128, draws)
        picks = rng.integers(0, count, size=(stop - start, count)) if selections is None else selections[start:stop]
        counts = np.stack([np.bincount(pick, minlength=count) for pick in picks])
        row_counts = counts @ sized
        weighted = counts.astype(np.float64) @ sums
        require(np.all(row_counts > 0), "DREAM-empty-whole-component-resample")
        actual[start:stop] = weighted / row_counts[:, None]
        fixed[start:stop] = weighted / n
    require(np.isfinite(actual).all() and np.isfinite(fixed).all(), "DREAM-nonfinite-bootstrap-result")
    return tuple(np.quantile(a, [.025, .975], axis=0, method="linear").T for a in (actual, fixed))


def ordinary_reduce(scores, labels, primary, sensitivity, n=QUESTIONS, draws=DRAWS, selections=None):
    require(type(scores) is list and len(scores) == 7, "exactly-seven-ordinary-DREAM-readers-required")
    labels = registered_labels(labels, n)
    components = groups_to_ids(primary, n)
    grouped_stems = groups_to_ids(sensitivity, n)
    require(all(len({grouped_stems[i] for i in section}) == 1 for section in primary),
            "DREAM-stem-sensitivity-is-not-a-primary-coarsening")
    each = [ordinary_metrics(rows, labels) for rows in scores]
    names = tuple(each[0])
    matrices = [np.column_stack([model[name] for name in names]) for model in each]
    paired = np.stack([matrices[k] - matrices[d] for k, d in PAIRS], axis=-1)
    accuracy = names.index("full/accuracy")
    comparisons, compare_meta = [], []
    for ncol, name in enumerate(names):
        comparisons.append(paired[:, ncol, :].mean(axis=-1))
        compare_meta.append((name, "adapted-contrast"))
    for slot in range(7):
        for kind in ("visibility/full_minus_withheld_accuracy", "visibility/withheld_minus_full_nll"):
            comparisons.append(each[slot][kind])
            compare_meta.append((f"{CHECKPOINTS[slot]}/{kind}", "reader-visibility"))
    for arm, side in (("KAM", 0), ("dot", 1)):
        for field in ("full/accuracy", "hide-dialogue/accuracy", "full/option_nll", "hide-dialogue/option_nll"):
            col = names.index(field)
            comparisons.append(np.column_stack([matrices[pair[side]][:, col] - matrices[0][:, col]
                                                 for pair in PAIRS]).mean(axis=-1))
            compare_meta.append((f"{arm}_minus_untouched/{field}", "untouched"))
    for i, seed in enumerate(SEEDS):
        comparisons.append(paired[:, accuracy, i])
        compare_meta.append((str(seed), "primary-by-seed"))
    design = np.column_stack(comparisons)
    interval, fixed = paired_intervals(design, components, draws, selections)
    stem, _ = paired_intervals(design, grouped_stems, draws)
    by_type = {}
    point = design.mean(axis=0)
    for i, (name, kind) in enumerate(compare_meta):
        by_type.setdefault(kind, {})[name] = {
            "point": float(point[i]), "paired_primary_component_interval_95": interval[i].tolist(),
            "fixed_observed_denominator_interval_95": fixed[i].tolist(),
            "bare_stem_sensitivity_interval_95": stem[i].tolist(),
        }
    for i, name in enumerate(names):
        by_type["adapted-contrast"][name]["paired_seed_differences"] = {
            str(seed): float(paired[:, i, side].mean()) for side, seed in enumerate(SEEDS)}
    primary_effect = by_type["adapted-contrast"]["full/accuracy"]
    individual = by_type["primary-by-seed"]
    wins = sum(entry["point"] > 0 for entry in individual.values())
    win_count = sum(int(each[k]["full/accuracy"].sum() - each[d]["full/accuracy"].sum()) for k, d in PAIRS)
    practical = 100 * win_count >= 2 * len(PAIRS) * n
    interval_low, interval_high = primary_effect["paired_primary_component_interval_95"]
    passes = practical and interval_low > 0 and wins >= 2
    disposition = ("practically_supported_KAM_gain" if passes else
                   "registered_useful_gain_excluded_by_upper_interval" if interval_high < .02 else
                   "registered_useful_gain_unresolved")
    rows = []
    for name, result in zip(CHECKPOINTS, each, strict=True):
        totals = {key: float(value.mean()) for key, value in result.items() if not key.endswith("/ties")}
        for mode in PLANS:
            totals[f"{mode}/tie_count"] = int(result[f"{mode}/ties"].sum())
            totals[f"{mode}/correct_count"] = int(result[f"{mode}/accuracy"].sum())
        rows.append({"reader": name, "metrics": totals})
    return {
        "native_questions": n, "per_reader_in_slot_order": rows,
        "first_original_option_accuracy": float((labels == 0).mean()), "uniform_blind_expected_accuracy": 1/3,
        "earliest_author_choice_wins_exact_ties": True,
        "primary_full_accuracy": {**primary_effect, "seed_specific": individual, "positive_seed_pairs": wins,
                                  "minimum_practical_gain": .02, "passes": passes, "decision": disposition},
        "all_paired_KAM_minus_dot_effects": by_type["adapted-contrast"],
        "per_reader_visibility_deltas": by_type["reader-visibility"],
        "untouched_comparisons": by_type["untouched"],
        "cluster_bootstrap": {"draws": draws, "PCG64_seed": SEED, "primary_groups": len(primary),
                              "bare_stem_groups": len(sensitivity), "complete_observed_denominator": n,
                              "primary_draw_denominator": "actual resampled rows",
                              "fixed_training_seed_pairs_equal_weight": True},
    }


def aligned_letter_scores(rows, n=QUESTIONS):
    require(type(rows) is list and len(rows) == 6*n, "DREAM-six-letter-reference-incomplete")
    store = [{} for _ in range(n)]
    for row, (ordinal, mode, slot) in zip(rows, coordinates("letters", n), strict=True):
        require((row["ordinal"], row["mode"], row["solution"]) == (ordinal, mode, slot) and
                type(row["logits"]) is list and len(row["logits"]) == 3 and all(finite(x) for x in row["logits"]),
                "DREAM-letter-reference-coordinate-changed")
        aligned = [0.] * 3
        for letter, candidate in enumerate(VIEWS[mode]):
            aligned[candidate] = row["logits"][letter]
        store[ordinal][mode] = aligned
    return store


def fuse(scores, order):
    return [fsum(scores[mode][j] for mode in order) / len(order) for j in range(3)]


def letter_diagnostics(score_rows, labels, n=QUESTIONS):
    """Pure diagnostic retained behind the E359 assessment custody boundary."""
    labels = registered_labels(labels, n)
    require(type(score_rows) is list and len(score_rows) == 7, "DREAM-letters-need-seven-readers")
    report = []
    for checkpoint, rows in zip(CHECKPOINTS, score_rows, strict=True):
        reference = aligned_letter_scores(rows, n)
        layout = {mode: quality(np.asarray([item[mode] for item in reference]), labels) for mode in LETTER_MODES}
        pooled = [quality(np.asarray([fuse(item, order) for item in reference]), labels)
                  for order in (LETTER_MODES, EVEN, ODD)]
        order_accuracy = {mode: float(item[1].mean()) for mode, item in layout.items()}
        all_correct = np.column_stack([item[2] for item in layout.values()]).all(axis=1)
        all_six, even, odd = pooled
        report.append({
            "model_key": checkpoint, "layout_accuracy": order_accuracy,
            "layout_exact_ties": {mode: int(item[3].sum()) for mode, item in layout.items()},
            "worst_order_accuracy": min(order_accuracy.values()), "all_six_strict_accuracy": float(all_correct.mean()),
            "aligned_six_accuracy": float(all_six[1].mean()), "aligned_six_strict_accuracy": float(all_six[2].mean()),
            "aligned_six_conditional_nll": float(all_six[4].mean()), "aligned_six_ties": int(all_six[3].sum()),
            "even_odd_agreement": float((even[0] == odd[0]).mean()),
            "even_triple_ties": int(even[3].sum()), "odd_triple_ties": int(odd[3].sum()),
            "even_vs_full_disagreements": int((even[0] != all_six[0]).sum()),
            "odd_vs_full_disagreements": int((odd[0] != all_six[0]).sum()),
        })
    return {"native_questions": n, "per_reader_in_slot_order": report, "raw_scores_exported": False}
