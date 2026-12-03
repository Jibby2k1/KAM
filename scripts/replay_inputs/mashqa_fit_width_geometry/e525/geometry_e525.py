"""Fit-only E511 matched roster manipulation, with geometry and counts only."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter

import numpy as np


ANCHORS = 235
NEW = 1105
SLOTS = 261
RESERVE = 128
CEILINGS = (32, 64, 128, 208)
CUT = 2. ** -20
RELATIVE_RANK = 2. ** -15
TOL = 2. ** -22
RIDGE = 2. ** -10
ROUND = 2 ** 30
EFFECT = .02
DEADLINE_S = 300


def need(ok, reason):
    if not ok:
        raise ValueError("e525-" + reason)


def limited(deadline):
    need(perf_counter() <= deadline, "bounded-geometry-phase-overrun")


@dataclass(frozen=True)
class Case:
    component: str
    historical: bool
    ordered_support_sizes: tuple
    common: int
    width: int
    query_delta: np.ndarray
    key_delta: np.ndarray


def stable(domain, item):
    return sha256(f"kam-e511-{domain}-v1\0{item}".encode()).digest()


def commitment(values):
    body = json.dumps(values, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return sha256(body).hexdigest()


def quota(cap, slots):
    total = sum(cap.values())
    need(0 < slots <= total, "fixed-quota-capacity")
    fraction = {g: divmod(slots * magnitude, total) for g, magnitude in cap.items()}
    result = {g: pair[0] for g, pair in fraction.items()}
    rest = slots - sum(result.values())
    order = sorted(cap, key=lambda g: (-fraction[g][1], stable("quota", g)))
    for g in order[:rest]:
        result[g] += 1
    need(sum(result.values()) == slots and all(0 <= result[g] <= cap[g] for g in cap), "independent-exact-quota-sums")
    return {g: n for g, n in result.items() if n}


def choose_hash(pool, by_index, quotas, cases):
    clusters = defaultdict(list)
    for i in pool:
        clusters[by_index[i]].append(i)
    return [i for group in sorted(quotas) for i in sorted(clusters[group], key=lambda v: stable("selection", cases[v].component))[:quotas[group]]]


def conditional(gram, acquired, features):
    ff = gram[np.ix_(features, features)]
    af = gram[np.ix_(acquired, features)]
    aa = gram[np.ix_(acquired, acquired)] + RIDGE * np.eye(len(acquired))
    return ff - af.T @ np.linalg.solve(aa, af)


def choose_greedy(gram, anchor, pool, by_index, quotas, cases, deadline):
    remaining = quotas.copy()
    score = conditional(gram, anchor, pool)
    numbers = [stable("selection", cases[i].component) for i in pool]
    in_use, picked, pivots = set(), [], []
    for _ in range(sum(quotas.values())):
        limited(deadline)
        available = [(local, global_i) for local, global_i in enumerate(pool)
                     if local not in in_use and remaining.get(by_index[global_i], 0)]
        diag = np.diag(score)
        need(np.isfinite(diag).all() and diag.min() >= -TOL, "stable-conditional-kernel-pivots")
        local, selected = min(available, key=lambda pair: (-int(np.rint(max(0., diag[pair[0]]) * ROUND)), numbers[pair[0]]))
        pivot = float(diag[local])
        vector = score[:, local].copy()
        score -= np.outer(vector, vector) / (RIDGE + pivot)
        remaining[by_index[selected]] -= 1
        picked.append(selected)
        pivots.append(pivot)
        in_use.add(local)
    need(not any(remaining.values()), "matched-greedy-remaining-stratum-quotas")

    acquired = anchor + picked
    key = gram[np.ix_(acquired, acquired)] + RIDGE * np.eye(len(acquired))
    independent = np.diag(np.linalg.cholesky(key))[len(anchor):] ** 2 - RIDGE
    error = float(np.max(np.abs(independent - pivots)))
    need(error < TOL, "independent-full-selected-pivot-replay")
    sample = sorted(set((0, len(picked) // 2, len(picked) - 1)))
    for j in sample:
        limited(deadline)
        direct = conditional(gram, anchor + picked[:j], [picked[j]])[0, 0]
        need(abs(direct - pivots[j]) < TOL, "independent-intermediate-direct-pivot-replay")
    return picked, {"selected_pivots_independent_cholesky_checks": len(picked),
                    "intermediate_independent_direct_solves": len(sample),
                    "maximum_full_pivot_abs_disagreement": error}


def spectrum(gram, roster):
    eigen = np.linalg.eigvalsh(gram[np.ix_(roster, roster)])
    need(np.isfinite(eigen).all() and eigen.min() >= -TOL and eigen[-1] > 0, "finite_psd_spectrum")
    clipped = eigen.clip(min=0)
    sigma_floor_squared = clipped[-1] * RELATIVE_RANK**2
    considered = clipped[clipped > sigma_floor_squared]
    return {
        "numerical_rank_at_relative_singular_threshold": len(considered),
        "effective_rank_participation_ratio": float(clipped.sum()**2 / (clipped @ clipped)),
        "largest_singular": float(np.sqrt(clipped[-1])),
        "smallest_retained_singular": float(np.sqrt(considered[0])),
    }


def diagnostics(residual):
    diag = np.diag(residual)
    need(np.isfinite(diag).all() and diag.min() >= -TOL and diag.max() <= 1. + TOL, "reserved-normalized-ridge-residual")
    clipped = diag.clip(0, 1)
    return {
        "mean": float(clipped.mean()), "median": float(np.median(clipped)),
        "q10": float(np.quantile(clipped, .1)), "q90": float(np.quantile(clipped, .9)),
        "count": len(clipped),
    }


def valid(case):
    vectors = (case.query_delta, case.key_delta)
    need(len(case.ordered_support_sizes) == 2 and min(case.ordered_support_sizes) > case.common >= 0 and
         sum(case.ordered_support_sizes) - case.common <= case.width - 2, "source-support-and-background-geometry")
    need(all(isinstance(x, np.ndarray) and x.ndim == 1 and x.dtype == np.float64 and
             np.isfinite(x).all() and len(x) > 0 for x in vectors), "binary64-fixed-feature-contrast")
    return [float(np.linalg.norm(x)) for x in vectors]


def run(cases, *, anchors=ANCHORS, new=NEW, slots=SLOTS, reserve=RESERVE):
    started = perf_counter()
    deadline = started + DEADLINE_S
    need(len(cases) == anchors + new and len({x.component for x in cases}) == len(cases) and
         sum(c.historical for c in cases) == anchors, "frozen-source-component-roster")
    need(len({(len(c.query_delta), len(c.key_delta)) for c in cases}) == 1, "same-original-carrier-plane-width")
    normalized_x, normalized_y = [], []
    hist, usable, attrition = [], [], Counter()
    ceilings = {}
    for i, case in enumerate(cases):
        limited(deadline)
        code = "anchor" if case.historical else "new"
        r, s = valid(case)
        need(np.isfinite(r) and np.isfinite(s), "finite-raw-contrast-norm")
        attrition[f"{code}_query_below_norm_floor"] += int(r <= CUT)
        attrition[f"{code}_key_below_norm_floor"] += int(s <= CUT)
        ceiling = next((c for c in CEILINGS if case.width <= c), None)
        attrition[f"{code}_width_above_fixed_maximum"] += int(ceiling is None)
        degenerate = min(r, s) <= CUT
        attrition[f"{code}_any_degenerate_contrast"] += int(degenerate)
        if ceiling is None or degenerate:
            continue
        ceilings[i] = ceiling
        normalized_x.append((i, case.query_delta / r))
        normalized_y.append((i, case.key_delta / s))
        if case.historical:
            hist.append(i)
        else:
            usable.append(i)
    summary = {
        "stage_source": "original-fit-only-mashqa",
        "common_historical_structural_anchors": anchors, "new_structural_groups": new,
        "nondegenerate_width_eligible_reference_anchors": len(hist), "new_groups_after_fixed_width_and_norm_filters": len(usable),
        "maximum_original_bank_width": max(case.width for case in cases), "fixed_width_ceiling": CEILINGS[-1],
        "attrition": dict(sorted(attrition.items())), "learner_run": False, "fresh_evaluation_available": False,
        "geometry_manipulation_admitted": False,
    }

    def stop(reason):
        return dict(summary, decision=reason, geometry_seconds=perf_counter() - started)

    if attrition["anchor_width_above_fixed_maximum"]:
        return stop("fixed_common_anchor_width_cap_stop")
    if not hist or len(usable) < reserve + slots:
        return stop("insufficient_nondegenerate_anchor_or_new_groups")
    ordered = [i for i, _ in normalized_x]
    index = {global_i: number for number, global_i in enumerate(ordered)}
    cases_valid = [cases[i] for i in ordered]
    x = np.stack([v for _, v in normalized_x])
    y = np.stack([v for _, v in normalized_y])
    anchored = [index[i] for i in hist]
    order = sorted([index[i] for i in usable], key=lambda j: stable("reserve", cases_valid[j].component))
    audit, pool = order[:reserve], order[reserve:]
    need(len(set(audit)) == reserve and not set(audit) & set(pool), "reserved-components-out-of-all-selectors")
    _, singular, right = np.linalg.svd(x[anchored], full_matrices=False)
    need(np.isfinite(singular).all() and singular[0] > 0, "anchor-query-singular-values")
    basis = right[singular > RELATIVE_RANK * singular[0]]
    within = x @ basis.T
    masses = 1 - np.square(within).sum(axis=1)
    need(masses.min() >= -TOL and masses.max() <= 1. + TOL and len(basis) > 0, "orthogonal-anchor-projector-bounds")
    labels = {}
    for j in pool:
        case = cases_valid[j]
        category = min(3, int(masses[j].clip(0, 1) * 4))
        labels[j] = (*case.ordered_support_sizes, case.common, ceilings[ordered[j]], category)
    stratum_counts = Counter(labels.values())
    capacity = {k: max(0, n - 1) for k, n in stratum_counts.items()}
    summary.update({"eligible_anchor_query_numerical_rank": len(basis), "reserved_fit_only_groups": len(audit),
                    "constrained_total_new_quota_capacity": sum(capacity.values()),
                    "strata_before_quota": len(capacity), "singleton_strata_without_quota": sum(n == 1 for n in stratum_counts.values()),
                    "reserved_fit_group_commitment_sha256": commitment([cases_valid[j].component for j in audit])})
    if sum(capacity.values()) < slots:
        return stop("insufficient_exact_matched_stratum_quota")
    quotas = quota(capacity, slots)
    qgram = x @ x.T
    zgram = (within @ within.T) * (y @ y.T)
    limited(deadline)
    fits = {"hash": choose_hash(pool, labels, quotas, cases_valid)}
    checks = {}
    for name, gram in (("query", qgram), ("lift", zgram)):
        fits[name], checks[name] = choose_greedy(gram, anchored, pool, labels, quotas, cases_valid, deadline)
    reports = {}
    names = tuple(fits)
    for name in names:
        valid_order = fits[name]
        need(len(valid_order) == len(set(valid_order)) == slots and not set(valid_order) & set(audit) and
             Counter(labels[j] for j in valid_order) == quotas, "recheck-every-arm-exact-structural-quota")
        whole = anchored + valid_order
        active = [cases_valid[j] for j in valid_order] + [c for c in cases if c.historical]
        need(len({case.component for case in active}) == anchors + slots, "all-common-structural-anchors-and-new")
        ward = Counter(next(c for c in CEILINGS if case.width <= c) for case in active)
        reports[name] = {
            "total_structural_groups_with_anchors": len(active), "total_endpoints": 2 * len(active),
            "selected_new_component_commitment_sha256": commitment(sorted(case.component for case in (cases_valid[j] for j in valid_order))),
            "selected_new_order_commitment_sha256": commitment([cases_valid[j].component for j in valid_order]),
            "exact_full_structural_roster_commitment_sha256": commitment(sorted(case.component for case in active)),
            "covered_width_ceiling_counts": dict(sorted(ward.items())),
            "raw_candidate_occurrences_in_both_original_endpoints": 2 * sum(case.width for case in active),
            "exact_ordered_support_ordinal_counts": [sum(case.ordered_support_sizes[k] for case in active) for k in (0, 1)],
            "exact_shared_support_ordinal_counts": sum(case.common for case in active),
            "exact_unfolded_exclusive_contrast_counts": sum((case.ordered_support_sizes[0] - case.common) *
                                                           (case.ordered_support_sizes[1] - case.common) for case in active),
            "reserved_query_ridge_residual": diagnostics(conditional(qgram, whole, audit)),
            "reserved_projected_lift_ridge_residual": diagnostics(conditional(zgram, whole, audit)),
            "query_gram_spectrum": spectrum(qgram, whole), "projected_lift_gram_spectrum": spectrum(zgram, whole),
        }
        limited(deadline)
    stratum_matrix = [list(key) + [num] for key, num in sorted(quotas.items())]
    fields = ("covered_width_ceiling_counts", "exact_ordered_support_ordinal_counts", "exact_shared_support_ordinal_counts",
              "exact_unfolded_exclusive_contrast_counts")
    need(all(tuple(reports["hash"][field] == reports[name][field] for field in fields) == (True,) * len(fields)
             for name in names), "independent-slot-marginal-total-parity")

    query_residual = {name: o["reserved_query_ridge_residual"]["mean"] for name, o in reports.items()}
    lift_residual = {name: o["reserved_projected_lift_ridge_residual"]["mean"] for name, o in reports.items()}
    primary = lift_residual["hash"] - lift_residual["lift"]
    secondary = query_residual["hash"] - query_residual["query"]
    mismatch = abs(query_residual["lift"] - query_residual["query"])
    summary.update({
        "decision": "geometry_manipulation_passed" if primary >= EFFECT else "geometry_manipulation_missed",
        "geometry_manipulation_admitted": bool(primary >= EFFECT), "geometry_margin_minimum": EFFECT,
        "joint_vs_hash_projected_lift_residual_reduction": primary, "query_vs_hash_query_residual_reduction": secondary,
        "secondary_query_manipulation_passed": bool(secondary >= EFFECT),
        "joint_vs_query_absolute_query_residual_difference": mismatch,
        "within_query_attribution_unresolved_due_to_query_residual_mismatch": bool(mismatch > EFFECT),
        "matched_quota_strata_count": len(quotas),
        "matched_quota_histogram_sha256": commitment(stratum_matrix), "identical_exact_ordered_stratum_quota_verified": True,
        "overlapping_new_group_counts": {f"{a}_and_{b}": len(set(fits[a]) & set(fits[b]))
                                          for i, a in enumerate(names) for b in names[i+1:]},
        "full_selector_reports": reports, "independent_selected_pivot_audits": checks, "geometry_seconds": perf_counter() - started,
    })
    return summary
