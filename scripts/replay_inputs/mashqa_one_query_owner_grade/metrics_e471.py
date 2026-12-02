"""Strict scoring and provenance-neutral reindexing for a frozen one-query role."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


DRAWS = 20_000
SEED = 471091
MEASURES = ("macro_ap", "strict_exclusive", "exact_any_cross_exclusive_tie")
PARTS = ("macro_recall", "macro_complete", "both_complete", "joint", "macro_shared_recall")
FITTED = ("true", "permuted", "query_blind", "conditional", "global", "donor")
FIXED = ("frozen_cosine", "bm25", "hybrid")
SEEDS = (451013, 451031, 451043, 451057, 451069)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(frozen=True)
class Paired:
    pairs: tuple
    support: tuple
    widths: np.ndarray
    union: np.ndarray
    both_feasible: np.ndarray
    offsets: np.ndarray


def stable_full_order(scores, ranks, offsets):
    require(scores.dtype == np.float64 and ranks.dtype == np.int32
            and scores.shape == ranks.shape and scores.ndim == 2
            and offsets.dtype == np.int64 and offsets.ndim == 1 and offsets[0] == 0
            and offsets[-1] == scores.shape[1] and np.all(np.diff(offsets) > 0)
            and np.isfinite(scores).all(), "e471-finite-full-ordered-scores")
    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
        original = np.broadcast_to(np.arange(b - a, dtype=np.int32), (scores.shape[0], b - a))
        want = np.lexsort((original, -scores[:, a:b]), axis=1)
        require(np.array_equal(ranks[:, a:b], want), "e471-inherited-stable-local-ordinal-ranking")


def paired_scope(twin_rows, strata_rows, label_rows, refs, offsets):
    n = len(offsets) - 1
    require(n > 0 and n % 2 == 0 and len(twin_rows) == len(strata_rows) == n // 2
            and len(label_rows) == n and len(refs) == offsets[-1], "e471-owner-complete-role-size")
    keys = {"component", "inventory", "twin", "question_ordinals", "candidate_width"}
    strata_keys = {"component", "question_ordinals", "union_cardinality", "individual_support_cardinalities",
                   "canonical_position_match", "any_strict_pair_position_match"}
    labels = []
    for i, (lo, hi, row) in enumerate(zip(offsets[:-1], offsets[1:], label_rows, strict=True)):
        require(type(row) is dict and set(row) == {"ordinal", "component", "support_ordinals"}
                and type(row["ordinal"]) is int and row["ordinal"] == i,
                "e471-original-owner-row-ordinal")
        support = row["support_ordinals"]
        require(type(support) is list and bool(support) and support == sorted(set(support))
                and all(type(k) is int and 0 <= k < hi - lo for k in support), "e471-exact-ordinal-support-set")
        labels.append(frozenset(support))
    unique = {name: set() for name in ("component", "inventory", "twin")}
    pairs, widths, unions, fits = [], [], [], []
    seen = set()
    for t, s in zip(twin_rows, strata_rows, strict=True):
        require(type(t) is dict and set(t) == keys and type(s) is dict and set(s) == strata_keys,
                "e471-original-pair-and-stratum-fields")
        pair = t["question_ordinals"]
        require(type(pair) is list and len(pair) == 2 and len(set(pair)) == 2
                and all(type(i) is int and 0 <= i < n and i not in seen for i in pair),
                "e471-disjoint-explicit-twin-ordinal-join")
        a, b = pair
        component = t["component"]
        require(s["question_ordinals"] == pair and s["component"] == component
                and label_rows[a]["component"] == label_rows[b]["component"] == component,
                "e471-same-original-pair-component")
        for name, earlier in unique.items():
            value = t[name]
            require(type(value) is str and value and value not in earlier, "e471-distinct-original-pair-identities")
            earlier.add(value)
        alo, ahi, blo, bhi = offsets[a], offsets[a+1], offsets[b], offsets[b+1]
        require(type(t["candidate_width"]) is int and t["candidate_width"] == ahi - alo == bhi - blo
                and np.array_equal(refs[alo:ahi], refs[blo:bhi]), "e471-exact-twin-full-key-inventory")
        gl, gr = labels[a], labels[b]
        union = len(gl | gr)
        require(bool(gl - gr) and bool(gr - gl) and s["union_cardinality"] == union
                and s["individual_support_cardinalities"] == [len(gl), len(gr)]
                and type(s["canonical_position_match"]) is bool and type(s["any_strict_pair_position_match"]) is bool
                and (not s["canonical_position_match"] or s["any_strict_pair_position_match"]),
                "e471-exact-qualified-owner-strata")
        seen.update(pair)
        pairs.append((a, b))
        widths.append((len(gl), len(gr)))
        unions.append(union)
        fits.append(max(len(gl), len(gr)) <= 5)
    require(seen == set(range(n)), "e471-owner-exact-entire-primary-cohort")
    return Paired(tuple(pairs), tuple(labels), np.array(widths, np.int64), np.array(unions, np.int64),
                  np.array(fits, bool), offsets)


def score_vectors(scores, ranks, paired):
    shape = (len(scores), len(paired.pairs))
    result = {m: np.zeros(shape, np.float64) for m in (*MEASURES, *(f"{x}{k}" for x in PARTS for k in (3, 5)))}
    shared_denominator = np.zeros(len(paired.pairs), dtype=bool)
    for i, (left, right) in enumerate(paired.pairs):
        lo, hi, ro, ri = paired.offsets[left], paired.offsets[left+1], paired.offsets[right], paired.offsets[right+1]
        a, b = paired.support[left], paired.support[right]
        al, bl = sorted(a-b), sorted(b-a)
        both_gold = sorted(a & b)
        la, rb = scores[:, lo:hi], scores[:, ro:ri]
        left_gap = la[:, al, None] - la[:, None, bl]
        right_gap = rb[:, bl, None] - rb[:, None, al]
        same = (left_gap == 0).any((1, 2)) | (right_gap == 0).any((1, 2))
        strict = (left_gap > 0).all((1, 2)) & (right_gap > 0).all((1, 2))
        result["strict_exclusive"][:, i] = strict
        result["exact_any_cross_exclusive_tie"][:, i] = same
        lr, rr = ranks[:, lo:hi], ranks[:, ro:ri]
        il, ir = np.isin(lr, sorted(a)), np.isin(rr, sorted(b))
        require(np.all(il.sum(1) == len(a)) and np.all(ir.sum(1) == len(b)), "e471-all-support-present-in-complete-rank")
        rank = np.arange(1, 1 + hi - lo)
        ap = ((il * np.cumsum(il, 1) / rank).sum(1) / len(a)
              + (ir * np.cumsum(ir, 1) / rank).sum(1) / len(b)) / 2
        result["macro_ap"][:, i] = ap
        for k in (3, 5):
            lc, rc = il[:, :k].sum(1), ir[:, :k].sum(1)
            ld, rd = lc == len(a), rc == len(b)
            result[f"macro_recall{k}"][:, i] = (lc / len(a) + rc / len(b)) / 2
            result[f"macro_complete{k}"][:, i] = (ld.astype(float) + rd) / 2
            result[f"both_complete{k}"][:, i] = ld & rd
            result[f"joint{k}"][:, i] = ld & rd & strict
            if both_gold:
                shared_denominator[i] = True
                good = np.isin(lr[:, :k], both_gold).sum(1) + np.isin(rr[:, :k], both_gold).sum(1)
                result[f"macro_shared_recall{k}"][:, i] = good / (2 * len(both_gold))
    return result, shared_denominator


def summarize(values, shared, arms, sizes, draws=DRAWS, seed=SEED):
    n = len(sizes)
    require(n > 0 and len(shared) == n and isinstance(arms, (tuple, list)), "e471-report-shape")
    indices = defaultdict(dict)
    for i, arm in enumerate(arms):
        require(set(arm) == {"arm", "seed"} and arm["seed"] not in indices[arm["arm"]], "e471-exact-arm-seed")
        indices[arm["arm"]][arm["seed"]] = i
    require(set(indices) == set(FITTED + FIXED)
            and all(set(indices[m]) == set(SEEDS) for m in FITTED)
            and all(set(indices[m]) == {0} for m in FIXED)
            and all(v.shape == (len(arms), n) and np.isfinite(v).all() for v in values.values()),
            "e471-complete-method-and-panel-roster")
    rowsets = {m: [indices[m][s] for s in SEEDS] if m in FITTED else [indices[m][0]] for m in indices}
    method_means = {}
    for m, rows in rowsets.items():
        method_means[m] = {}
        for metric, data in values.items():
            use = data[rows][:, shared] if metric.startswith("macro_shared") else data[rows]
            method_means[m][metric] = float(use.mean()) if use.size else None
    rng = np.random.Generator(np.random.PCG64(seed))
    groups = rng.multinomial(n, np.full(n, 1/n), size=draws) / n
    fits = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1/len(SEEDS)), size=draws) / len(SEEDS)
    differences = {}
    comparisons = [("conditional", x) for x in ("true", "global", "donor", "hybrid")]
    comparisons.extend((("global", "true"), ("donor", "true"), ("true", "hybrid"), ("conditional", "permuted")))
    for l, r in comparisons:
        report = {}
        for metric in ("strict_exclusive", "macro_complete5", "joint5", "macro_ap"):
            delta = values[metric][rowsets[l]] - values[metric][rowsets[r]]
            by_doc = groups @ delta.T
            crossed = (by_doc * fits).sum(axis=1)
            per_seed = delta.mean(axis=1)
            report[metric] = {"mean": float(delta.mean()),
                              "component_only_95": np.quantile(by_doc.mean(1), [0.025, 0.975]).tolist(),
                              "crossed_component_seed_95": np.quantile(crossed, [0.025, 0.975]).tolist(),
                              "per_seed_delta": per_seed.tolist(), "favorable_seeds": int((per_seed > 0).sum())}
        differences[f"{l}_minus_{r}"] = report
    return {"components": n, "questions": 2*n, "source_union_at_most_five": int((sizes <= 5).sum()),
            "shared_support_recall_components": int(shared.sum()), "means": method_means, "paired": differences}


def practical(summary):
    paired = summary["paired"]
    stock, global_mean, donor = [paired[f"conditional_minus_{m}"] for m in ("true", "global", "donor")]

    def lower(report, metric):
        return report[metric]["crossed_component_seed_95"][0]

    checks = {
        "strict_at_least_five_points_over_stock_and_global": all(p["strict_exclusive"]["mean"] >= .05 for p in (stock, global_mean)),
        "strict_paired_lower_above_zero_against_stock_and_global": all(lower(p, "strict_exclusive") > 0 for p in (stock, global_mean)),
        "four_of_five_fits_favor_conditional_over_stock": stock["strict_exclusive"]["favorable_seeds"] >= 4,
        "conditional_minus_donor_strict_lower_above_zero": lower(donor, "strict_exclusive") > 0,
        "complete_at_five_lower_at_least_minus_three": lower(stock, "macro_complete5") >= -.03,
        "joint_at_five_lower_at_least_minus_three": lower(stock, "joint5") >= -.03,
    }
    return {"checks": checks, "passed": all(checks.values())}


def exact_direction_audit(scores, arms, paired):
    """Difference fields use exact stored binary64 values, including signed ties."""
    from fractions import Fraction

    methods = ("global", "conditional", "donor")
    column = {(a["arm"], a["seed"]): i for i, a in enumerate(arms)}

    def fields(row, left, right):
        o = paired.offsets
        first = scores[row, o[left]:o[left+1]]
        second = scores[row, o[right]:o[right+1]]
        return tuple(Fraction(float(a)) - Fraction(float(b)) for a, b in zip(first, second, strict=True))

    def orientation(d, a, b):
        gap = min(d[i] for i in a) - max(d[j] for j in b)
        return (gap > 0) - (gap < 0)

    sums = {m: {"exact_difference_vector_changes": 0, "any_direction_sign_changes": 0,
                "maximum_absolute_difference_drift": 0.0, "max_absolute_difference_drift_exact": "0",
                "strict_direction_improvable_component_seed_cases": 0} for m in methods}
    maxima = {m: Fraction(0) for m in methods}
    for left, right in paired.pairs:
        a, b = paired.support[left] - paired.support[right], paired.support[right] - paired.support[left]
        for seed in SEEDS:
            stock = fields(column["true", seed], left, right)
            before = orientation(stock, a, b)
            for m in methods:
                entry = sums[m]
                projected = fields(column[m, seed], left, right)
                diff = max(abs(x-y) for x,y in zip(stock, projected, strict=True))
                sign = orientation(projected, a, b)
                entry["exact_difference_vector_changes"] += int(diff != 0)
                entry["any_direction_sign_changes"] += int(before != sign)
                entry["strict_direction_improvable_component_seed_cases"] += int(sign > 0)
                maxima[m] = max(maxima[m], diff)
    for m, value in maxima.items():
        sums[m]["maximum_absolute_difference_drift"] = float(value)
        sums[m]["max_absolute_difference_drift_exact"] = str(value)
    return sums


def full_report(scores, ranks, arms, paired, *, draws=DRAWS):
    data, shared = score_vectors(scores, ranks, paired)
    all_mask = np.ones(len(paired.pairs), bool)
    subsets = {"all_components": all_mask, "union_fits_at_five": paired.union <= 5,
               "union_above_five": paired.union > 5, "both_endpoint_supports_fit_at_five": paired.both_feasible,
               "some_endpoint_support_above_five": ~paired.both_feasible}
    report = {name: summarize({k: v[:, mask] for k, v in data.items()}, shared[mask], arms, paired.union[mask], draws=draws)
              for name, mask in subsets.items() if np.any(mask)}
    return {"strata": report, "whole_primary_decision": practical(report["all_components"]),
            "exact_direction_audit": exact_direction_audit(scores, arms, paired)}
