"""Exact ordinal ContractNLI twin metrics and paired document inference."""
from collections import Counter
from dataclasses import dataclass

import numpy as np


SEEDS = (430013, 430031, 430043, 430057, 430069)
PLAIN = ("frozen_cosine", "bm25", "template_position", "hybrid")
FITTED = ("true", "permuted", "query_blind")
ARMS = [{"arm": a, "seed": 0} for a in PLAIN] + [{"arm": a, "seed": s} for a in FITTED for s in SEEDS]
METHODS = PLAIN + FITTED
DRAWS = 20_000
BOOTSTRAP = 430091
CUTS = (3, 5)


def need(condition, code):
    if not condition:
        raise ValueError(code)


@dataclass(frozen=True)
class Twin:
    support_a: tuple
    support_b: tuple
    group: str


def exact_ranks(scores, offsets):
    # Lexicographically order descending stored score then ascending author ordinal.
    ranks = np.empty(scores.shape, dtype=np.int32)
    for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
        ordinal = np.broadcast_to(np.arange(hi - lo, dtype=np.int32), (len(scores), hi - lo))
        ranks[:, lo:hi] = np.lexsort((ordinal, -scores[:, lo:hi]), axis=-1)
    return ranks


class Bootstrap:
    def __init__(self, groups, seed, draws=DRAWS):
        groups = tuple(groups)
        need(len(groups) > 1 and len(groups) == len(set(groups)) and type(draws) is int and draws > 1,
             "bootstrap-document-independence")
        rng = np.random.Generator(np.random.PCG64(seed))
        by_document = len(groups)
        self.doc = rng.multinomial(by_document, np.full(by_document, 1. / by_document), size=draws)
        seed_rng = np.random.Generator(np.random.PCG64(seed + 1))
        self.fit = seed_rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1. / len(SEEDS)), size=draws)
        self.n = by_document

    def interval(self, delta):
        need(delta.shape == (len(SEEDS), self.n) and np.isfinite(delta).all(),
             "bootstrap-paired-shape")
        by_seed = self.doc @ delta.T / self.n
        fixed = 100. * by_seed.mean(axis=1)
        crossed = 100. * (by_seed * self.fit).sum(axis=1) / len(SEEDS)
        return {
            "point_pp": float(100. * delta.mean()),
            "per_seed_pp": (100. * delta.mean(axis=1)).tolist(),
            "paired_document95_pp": np.quantile(fixed, [.025, .975]).tolist(),
            "crossed_document_seed95_pp": np.quantile(crossed, [.025, .975]).tolist(),
            "paired_document_one_sided_lower95_pp": float(np.quantile(fixed, .05)),
            "crossed_document_seed_one_sided_lower95_pp": float(np.quantile(crossed, .05)),
            "favorable_seeds": int((delta.mean(axis=1) > 0.).sum()),
        }


def roster_indices(arms=ARMS):
    return {m: [i for i, arm in enumerate(arms) if arm["arm"] == m] for m in METHODS}


def endpoint(scores, ranks, support):
    narm, width = scores.shape
    need(bool(support) and len(support) == len(set(support)) and min(support) >= 0
         and max(support) < width, "endpoints-bound-support")
    hit = np.isin(ranks, support)
    need(np.all(hit.sum(axis=1) == len(support)), "endpoint-support-mask-cardinality")
    ranked_hits_at = np.cumsum(hit, axis=1, dtype=np.int32)
    result = {
        "macro_average_precision": (ranked_hits_at * hit / np.arange(1, width + 1)).sum(axis=1) / len(support)
    }
    for k in CUTS:
        found = hit[:, :k].sum(axis=1)
        result[f"macro_recall@{k}"] = found / len(support)
        result[f"complete@{k}"] = found == len(support)
    ordered = np.take_along_axis(scores, ranks, axis=1)
    tied_adjacent = ordered[:, 1:] == ordered[:, :-1]
    if width > 1:
        group_start = tied_adjacent & ~np.pad(tied_adjacent[:, :-1], ((0, 0), (1, 0)))
        tie_counts = group_start.sum(axis=1)
    else:
        tie_counts = np.zeros(narm, dtype=np.int32)
    tie_info = {"endpoint_with_exact_score_tie_anywhere": tied_adjacent.any(axis=1),
                "whole_pool_exact_tie_adjacent_count": tied_adjacent.sum(axis=1),
                "whole_pool_exact_tie_group_count": tie_counts}
    return result, tie_info


def trait(scores, own, rival):
    # Score comparison, independent of the stable fallback used by AP and recall.
    pair_a = scores[:, own, None]
    pair_b = scores[:, None, rival]
    strict = (pair_a > pair_b).all(axis=(1, 2))
    ties = (pair_a == pair_b).sum(axis=(1, 2))
    return strict, ties


def check_query_blind(scores, offsets, indices):
    for endpoint_index in range(0, len(offsets) - 1, 2):
        lo, mid, hi = offsets[endpoint_index:endpoint_index + 3]
        need(mid - lo == hi - mid, "twin-inventory-equal-width")
        p = scores[indices, lo:mid].view(np.uint64)
        q = scores[indices, mid:hi].view(np.uint64)
        need(np.array_equal(p, q), "query-blind-logits-not-bit-identical")


def summarize(raw, roster):
    return {metric: {m: {"pooled": float(values[idx].mean()),
                        "row_means_by_seed": values[idx].mean(axis=1).tolist(),
                        "row_sums_by_seed": values[idx].sum(axis=1, dtype=np.float64).tolist()}
                     for m, idx in roster.items()} for metric, values in raw.items()}


def tie_details(raw, roster):
    return {metric: {m: values[idx].sum(axis=1, dtype=np.int64).tolist() for m, idx in roster.items()}
            for metric, values in raw.items()}


def paired_metrics(data, roster, bootstrap):
    return {metric: {name: bootstrap.interval(values[roster["true"]].astype(np.float64)
                                               - values[roster[name]])
                     for name in METHODS if name != "true"} for metric, values in data.items()}


def matched_null_tallies(data, roster):
    a = data[roster["permuted"]]
    b = data[roster["true"]]
    return {
        "per_seed_true_wins": (b > a).sum(axis=1).tolist(),
        "per_seed_permuted_wins": (b < a).sum(axis=1).tolist(),
        "per_seed_ties": (b == a).sum(axis=1).tolist(),
    }


def grade(scores, offsets, ranks, twins, role, *, draws=DRAWS):
    n = len(twins)
    need(role in ("dev", "test") and len(offsets) == 2 * n + 1 and n > 1
         and scores.shape == ranks.shape == (len(ARMS), int(offsets[-1]))
         and scores.dtype == np.float64 and ranks.dtype == np.int32
         and offsets.dtype == np.int64 and offsets[0] == 0 and (np.diff(offsets) > 0).all()
         and np.isfinite(scores).all(), "score-input-geometry")
    need(np.array_equal(exact_ranks(scores, offsets), ranks), "stable-author-ordinal-rank-replay")
    roster = roster_indices()
    check_query_blind(scores, offsets, roster["query_blind"])
    ordinary_rows, ordinary_tie_rows, twin_rows, twin_tie_rows = [], [], [], []
    cap = Counter()
    union_sizes, gold_arities, ordered_widths = Counter(), Counter(), Counter()
    exclusive_pair_count = 0
    for i, twin in enumerate(twins):
        lo, mid, hi = offsets[2 * i:2 * i + 3]
        a, b = set(twin.support_a), set(twin.support_b)
        x, y = sorted(a - b), sorted(b - a)
        need(bool(x) and bool(y), "native-mutual-exclusivity")
        left, left_ties = endpoint(scores[:, lo:mid], ranks[:, lo:mid], twin.support_a)
        right, right_ties = endpoint(scores[:, mid:hi], ranks[:, mid:hi], twin.support_b)
        rleft, tleft = trait(scores[:, lo:mid], x, y)
        rright, tright = trait(scores[:, mid:hi], y, x)
        exclusive_pair_count += 2 * len(x) * len(y)
        strict = rleft & rright
        twin_stats = {"strict_exclusive_reversal": strict}
        for k in CUTS:
            both = left[f"complete@{k}"] & right[f"complete@{k}"]
            twin_stats[f"both_complete@{k}"] = both
            twin_stats[f"joint_strict_and_both_complete@{k}"] = strict & both
            cap[f"individual_complete_possible_endpoints@{k}"] += int(len(a) <= k) + int(len(b) <= k)
            cap[f"query_aware_both_complete_possible_twins@{k}"] += int(max(len(a), len(b)) <= k)
            cap[f"common_list_both_complete_possible_twins@{k}"] += int(len(a | b) <= k)
        ordinary_rows.extend((left, right))
        ordinary_tie_rows.extend((left_ties, right_ties))
        twin_rows.append(twin_stats)
        twin_tie_rows.append({"twin_with_any_exact_exclusive_tie": (tleft + tright) > 0,
                              "endpoint_with_exact_exclusive_tie": (tleft > 0).astype(np.int32) + (tright > 0),
                              "exclusive_tied_ordered_pair_count": tleft + tright,
                              "twin_with_any_exact_tie_anywhere": (
                                  left_ties["endpoint_with_exact_score_tie_anywhere"] |
                                  right_ties["endpoint_with_exact_score_tie_anywhere"])})
        union_sizes[len(a | b)] += 1
        gold_arities.update([len(a), len(b)])
        ordered_widths[int(mid - lo)] += 1
    def stack(records):
        return {metric: np.stack([r[metric] for r in records], axis=1) for metric in records[0]}

    ordinary, twin = stack(ordinary_rows), stack(twin_rows)
    grouped_ordinary = {metric: values.reshape(len(ARMS), n, 2).mean(axis=2)
                        for metric, values in ordinary.items()}
    boot = Bootstrap([doc.group for doc in twins], BOOTSTRAP if role == "test" else BOOTSTRAP + 100, draws)
    twin_diff, ordinary_diff = paired_metrics(twin, roster, boot), paired_metrics(grouped_ordinary, roster, boot)
    primary = twin_diff["strict_exclusive_reversal"]["hybrid"]
    pfrac = twin["strict_exclusive_reversal"][roster["true"]].sum()
    hfrac = twin["strict_exclusive_reversal"][roster["hybrid"]].sum() * len(SEEDS)
    dev_gate = {
        "held_registered": role == "test",
        "strict_true_minus_hybrid_minimum_five_points": bool(20 * (pfrac - hfrac) >= n * len(SEEDS)),
        "strict_true_minus_hybrid_paired95_lower_above_zero": primary["paired_document95_pp"][0] > 0.,
        "strict_true_minus_hybrid_favorable_seeds_at_least_four": primary["favorable_seeds"] >= 4,
    }
    dev_gate["mechanism_gate_passed"] = all(dev_gate.values()) if role == "test" else None
    noninferiority = {"held_registered": role == "test", "margin_pp": -3., "metrics": {}}
    for metric, lane in (("joint_strict_and_both_complete@5", twin_diff), ("complete@5", ordinary_diff)):
        ci = lane[metric]["hybrid"]
        noninferiority["metrics"][metric] = {
            "paired_lower_endpoint_pp": ci["paired_document95_pp"][0],
            "paired_one_sided_lower95_pp": ci["paired_document_one_sided_lower95_pp"],
            "paired_lower_endpoint_above_minus_three": ci["paired_document95_pp"][0] > -3.,
            "one_sided_lower95_above_minus_three": ci["paired_document_one_sided_lower95_pp"] > -3.,
        }
    primary_values = twin["strict_exclusive_reversal"]
    permutation = matched_null_tallies(primary_values, roster)
    diff_counts = primary_values[roster["true"]].sum(axis=1) - primary_values[roster["permuted"]].sum(axis=1)
    need(np.array_equal(diff_counts, np.asarray(permutation["per_seed_true_wins"])
                        - np.asarray(permutation["per_seed_permuted_wins"])), "matched-null-reconciliation")
    permutation["arithmetic_check_exact"] = True
    permutation["per_seed_net_strict_twins"] = diff_counts.tolist()
    null_interval = twin_diff["strict_exclusive_reversal"]["permuted"]
    permutation["strict_point_above_null"] = null_interval["point_pp"] > 0.
    permutation["strict_paired95_lower_above_null"] = null_interval["paired_document95_pp"][0] > 0.
    return {
        "cohort": {"role": role, "document_components": n, "endpoints": 2 * n,
                   "candidate_instances": int(offsets[-1]), "twins": n,
                   "candidate_width_histogram_per_document": dict(sorted(ordered_widths.items())),
                   "joint_support_union_histogram": dict(sorted(union_sizes.items())),
                   "support_arity_histogram_per_endpoint": dict(sorted(gold_arities.items())),
                   "bidirectional_exclusive_pair_comparisons_per_arm": exclusive_pair_count},
        "capacity": dict(sorted(cap.items())), "ordinary": summarize(ordinary, roster),
        "twin": summarize(twin, roster), "ordinary_true_minus_control": ordinary_diff,
        "twin_true_minus_control": twin_diff,
        "ordinary_exact_ties_by_seed": tie_details(stack(ordinary_tie_rows), roster),
        "twin_exact_ties_by_seed": tie_details(stack(twin_tie_rows), roster),
        "mechanism_comparison_with_hybrid": dev_gate, "noninferiority_against_hybrid": noninferiority,
        "strict_matched_null_truth_pair_check": permutation,
        "query_blind_bit_identical_every_twin_every_seed": True,
        "bootstrap": {"draws": draws, "per_split_seed": BOOTSTRAP if role == "test" else BOOTSTRAP + 100,
                      "seed_resample_seed_delta": 1,
                      "fixed": "same paired document draw and original five seed average",
                      "crossed": "same paired document draw and independent common resample of five fit seeds"},
    }
