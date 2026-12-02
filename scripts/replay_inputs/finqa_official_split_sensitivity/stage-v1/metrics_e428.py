"""Independent fixed-cohort E428 decisions, score margins and paired intervals."""

from math import fsum

import numpy as np

from e424_io import need

SEEDS = (424013, 424031, 424043, 424057, 424069)
BASE, GENUINE, BACKGROUND = ("nll_only", "genuine_twin", "matched_background")
METHODS = (BASE, GENUINE, BACKGROUND)
AXES = [(arm, seed) for arm in METHODS for seed in SEEDS]
CONTRASTS = ((GENUINE, BASE), (GENUINE, BACKGROUND), (BACKGROUND, BASE))
DRAWS = 20000
ORDINARY_SEED = 428211
TWIN_SEED = 428223
STRESS_FLOOR = 1e-5


def metric_rule(contrast, threshold):
    return {"point_meets_minimum_pp": contrast["point_pp"] >= threshold,
            "fixed_seed_lower_above_zero": contrast["fixed_seed_report_cluster95_pp"][0] > 0.,
            "positive_seed_count": sum(x > 0. for x in contrast["per_seed_pp"])}


def decision(ordinary_diff, strict_base_diff, strict_background_diff):
    ordinary = ordinary_diff["fixed_seed_report_cluster95_pp"][0] > -2.
    against_base = metric_rule(strict_base_diff, 5.)
    against_background = metric_rule(strict_background_diff, 3.)
    twin = all(row["point_meets_minimum_pp"] and row["fixed_seed_lower_above_zero"]
               and row["positive_seed_count"] >= 4 for row in (against_base, against_background))
    return {"passes": ordinary and twin, "ordinary_noninferiority": ordinary,
            "twin_specific_gain": twin, "strict_genuine_minus_nll": against_base,
            "strict_genuine_minus_matched_background": against_background}


def stable_ranks(scores, offsets):
    result = np.empty(scores.shape, dtype=np.int32)
    for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
        order = np.argsort(-scores[:, lo:hi], kind="stable", axis=1)
        result[:, lo:hi] = order
    return result


class PairedIntervals:
    def __init__(self, group_ids, seed, draws):
        _, self.group_of_row, sizes = np.unique(group_ids, return_inverse=True, return_counts=True)
        self.sizes = sizes
        n = len(sizes)
        need(n >= 2, "e428-interval-report-components")
        cluster_stream, seed_stream = np.random.SeedSequence(seed).spawn(2)
        reports = np.random.default_rng(cluster_stream)
        seeds = np.random.default_rng(seed_stream)
        self.cluster_counts = reports.multinomial(n, np.full(n, 1. / n), size=draws).astype(np.int32)
        self.denom = self.cluster_counts @ sizes
        count = len(SEEDS)
        self.seed_counts = seeds.multinomial(count, np.full(count, 1. / count), size=draws)
        self.denom_seed = count * self.denom

    def describe(self, differences, *, crossed=True):
        need(differences.shape == (len(SEEDS), len(self.group_of_row))
             and np.isfinite(differences).all(), "e428-paired-difference-shape")
        sums = np.stack([np.bincount(self.group_of_row, weights=row, minlength=len(self.sizes))
                         for row in differences])
        average = sums.mean(axis=0)
        fixed = 100. * (self.cluster_counts @ average) / self.denom
        delete = 100. * (average.sum() - average) / (len(self.group_of_row) - self.sizes)
        result = {"point_pp": float(100. * differences.mean()), "per_seed_pp": (100. * differences.mean(axis=1)).tolist(),
                  "fixed_seed_report_cluster95_pp": np.quantile(fixed, [.025, .975]).tolist(),
                  "leave_one_report_component_range_pp": [float(delete.min()), float(delete.max())],
                  "nonzero_rows_by_seed": np.count_nonzero(differences, axis=1).tolist()}
        if crossed:
            draws = (self.cluster_counts @ sums.T) * self.seed_counts
            values = 100. * draws.sum(axis=1) / self.denom_seed
            result["crossed_report_seed_cluster95_pp"] = np.quantile(values, [.025, .975]).tolist()
        return result


def bounded_complete(logits, gold, epsilon, k=3):
    if len(gold) > k:
        return 0., 0.
    certainly_in = True
    can_be_in = True
    for a in gold:
        other = np.delete(logits, a)
        can_beat = np.count_nonzero(other >= logits[a] - 2. * epsilon)
        must_beat = np.count_nonzero(other > logits[a] + 2. * epsilon)
        certainly_in &= can_beat < k
        can_be_in &= must_beat < k
    return float(certainly_in), float(can_be_in)


def per_query(values, ranks, offsets, gold, radius):
    shape = (len(values), len(gold))
    out = {k: np.empty(shape, dtype=np.float64)
           for k in ("complete_at_3", "recall_at_3", "complete_at_5", "recall_at_5")}
    loss, ties, lower, upper = (np.zeros(shape, dtype=np.float64) for _ in range(4))
    for q, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        target = gold[q]
        for arm, logits in enumerate(values[:, lo:hi]):
            rank = ranks[arm, lo:hi]
            for k in (3, 5):
                hits = len(target.intersection(rank[:k]))
                out[f"complete_at_{k}"][arm, q] = hits == len(target)
                out[f"recall_at_{k}"][arm, q] = hits / len(target)
            peak = float(logits.max())
            loss[arm, q] = peak + np.log(np.exp(logits - peak).sum()) - float(logits[list(target)].mean())
            if len(logits) > 3:
                ties[arm, q] = logits[rank[2]] == logits[rank[3]]
            lower[arm, q], upper[arm, q] = bounded_complete(logits, target, radius[arm, q])
    return out, loss, ties, lower, upper


def per_twin(values, ranks, offsets, gold, pairs, radius, complete):
    shape = (len(values), len(pairs))
    keys = ("strict_exclusive", "strict_and_complete_at_3", "crossover_complete_at_3")
    main, lo, hi = ({k: np.empty(shape, dtype=np.float64) for k in keys} for _ in range(3))
    weakest, normalized, ties = (np.empty(shape, dtype=np.float64) for _ in range(3))
    for j, (a, b) in enumerate(pairs):
        sa, sb = (slice(*offsets[i:i + 2]) for i in (a, b))
        ga, gb = gold[a], gold[b]
        own, rival = sorted(ga - gb), sorted(gb - ga)
        for arm in range(len(values)):
            A, B = values[arm, sa], values[arm, sb]
            m_a, m_b = float(A[own].min() - A[rival].max()), float(B[rival].min() - B[own].max())
            ea, eb = radius[arm, a], radius[arm, b]
            weakest[arm, j] = min(m_a, m_b)
            normalized[arm, j] = min(m_a / max(1., float(np.ptp(A))), m_b / max(1., float(np.ptp(B))))
            ties[arm, j] = m_a == 0. or m_b == 0.
            strict = float(m_a > 0. and m_b > 0.)
            strict_lower = float(m_a > 2. * ea and m_b > 2. * eb)
            strict_upper = float(m_a > -2. * ea and m_b > -2. * eb)
            own_a, own_b = complete[arm, a], complete[arm, b]
            cross_a = float(ga <= set(ranks[arm, sb][:3]))
            cross_b = float(gb <= set(ranks[arm, sa][:3]))
            aa, bb = bounded_complete(A, ga, ea), bounded_complete(B, gb, eb)
            ab, ba = bounded_complete(B, ga, eb), bounded_complete(A, gb, ea)
            main[keys[0]][arm, j] = strict
            main[keys[1]][arm, j] = strict * own_a * own_b
            main[keys[2]][arm, j] = (own_a + own_b - cross_a - cross_b) / 2.
            lo[keys[0]][arm, j], hi[keys[0]][arm, j] = strict_lower, strict_upper
            lo[keys[1]][arm, j], hi[keys[1]][arm, j] = strict_lower * aa[0] * bb[0], strict_upper * aa[1] * bb[1]
            lo[keys[2]][arm, j] = (aa[0] + bb[0] - ab[1] - ba[1]) / 2.
            hi[keys[2]][arm, j] = (aa[1] + bb[1] - ab[0] - ba[0]) / 2.
    return main, lo, hi, weakest, normalized, ties


def groups(values):
    size = len(SEEDS)
    return {arm: values[i * size:(i + 1) * size] for i, arm in enumerate(METHODS)}


def methods_summary(values):
    return {arm: {"pooled_mean": float(rows.mean()), "mean_by_seed": rows.mean(axis=1).tolist(),
                  "sum_by_seed": rows.sum(axis=1).tolist()}
            for arm, rows in groups(values).items()}


def method_quantiles(values):
    return {arm: {"pooled_q05_median_q95": np.quantile(rows, [.05, .5, .95]).tolist(),
                  "mean_by_seed": rows.mean(axis=1).tolist()} for arm, rows in groups(values).items()}


def paired(values, intervals):
    parts = groups(values)
    return {f"{a}_minus_{b}": intervals.describe(parts[a] - parts[b]) for a, b in CONTRASTS}


def stress(lower, upper, intervals):
    lows, highs = groups(lower), groups(upper)
    return {f"{a}_minus_{b}": {"adverse": intervals.describe(lows[a] - highs[b], crossed=False),
                              "favorable": intervals.describe(highs[a] - lows[b], crossed=False)}
            for a, b in CONTRASTS}


def measure(scores, ranks, offsets, gold, components, pairs, reconstructed, draws=DRAWS):
    n, p = len(gold), len(pairs)
    need(scores.shape == ranks.shape == reconstructed.shape == (len(AXES), int(offsets[-1]))
         and len(components) == n and offsets.shape == (n + 1,) and np.isfinite(scores).all()
         and np.isfinite(reconstructed).all(), "e428-grade-measure-shape")
    values = scores.astype(np.float64)
    error = np.empty((len(values), n), dtype=np.float64)
    radius = np.empty_like(error)
    for q, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        row = values[:, lo:hi]
        error[:, q] = np.max(abs(row - reconstructed[:, lo:hi]), axis=1)
        radius[:, q] = np.maximum(STRESS_FLOOR * np.maximum(1., np.ptp(row, axis=1)), error[:, q])
    ordinary, losses, boundary, low, high = per_query(values, ranks, offsets, gold, radius)
    need(p > 0 and len(ordinary["complete_at_3"][0]) == n, "e428-complete-ordinary-denominator")
    ordinary_intervals = PairedIntervals(components, ORDINARY_SEED, draws)
    ordinary_output = {"scores": {k: methods_summary(v) for k, v in ordinary.items()},
                       "paired": {k: paired(v, ordinary_intervals) for k, v in ordinary.items()},
                       "complete_at_3_fp64_stress": stress(low, high, ordinary_intervals)}
    del ordinary_intervals
    twin, t_low, t_high, margins, normalized, exact_ties = per_twin(
        values, ranks, offsets, gold, pairs, radius, ordinary["complete_at_3"])
    twin_intervals = PairedIntervals([components[a] for a, _ in pairs], TWIN_SEED, draws)
    twin_output = {"scores": {k: methods_summary(v) for k, v in twin.items()},
                   "paired": {k: paired(v, twin_intervals) for k, v in twin.items()},
                   "fp64_stress": {k: stress(t_low[k], t_high[k], twin_intervals) for k in twin}}
    nll_key, bg_key = f"{GENUINE}_minus_{BASE}", f"{GENUINE}_minus_{BACKGROUND}"
    committed = decision(ordinary_output["paired"]["complete_at_3"][nll_key],
                         twin_output["paired"]["strict_exclusive"][nll_key],
                         twin_output["paired"]["strict_exclusive"][bg_key])
    diagnostics = {"positive_nll_nats": methods_summary(losses),
                   "exact_top3_boundary_ties": methods_summary(boundary),
                   "exact_twin_endpoint_margin_ties": methods_summary(exact_ties),
                   "weakest_exclusive_raw_logit_margin": method_quantiles(margins),
                   "weakest_exclusive_range_normalized_margin": method_quantiles(normalized),
                   "fp64_max_abs_replay_delta_by_arm_seed": error.max(axis=1).tolist(),
                   "largest_stress_radius_by_arm_seed": radius.max(axis=1).tolist(),
                   "stress_floor_multiplier": STRESS_FLOOR}
    return {"ordinary": ordinary_output, "twins": twin_output, "diagnostics": diagnostics, "decision": committed}
