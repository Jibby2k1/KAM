"""Target-reference fit geometry, with selection and original audit inputs separated."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np


CEILINGS = (32, 64, 128, 208, 256)
COUNTS = (235, 1105, 128, 128, 849)
TOL = 2. ** -22


def need(ok, why):
    if not ok:
        raise ValueError("e545-" + why)


@dataclass(frozen=True)
class Roles:
    anchor: tuple
    reference: tuple
    candidates: tuple
    audit: tuple


def reference_hash(component):
    return sha256(b"kam-e545-reference-v1\0" + component.encode("ascii")).digest()


def freeze_roles(rows, geo, expected_reserve, counts=COUNTS):
    anchors, novel, n_audit, n_ref, n_pool = counts
    need(len(rows) == len({c for c, _ in rows}) == anchors + novel and
         sum(is_anchor for _, is_anchor in rows) == anchors and n_audit + n_ref + n_pool == novel,
         "exact-structural-frame-and-role-counts")
    old = tuple(c for c, is_anchor in rows if is_anchor)
    newcomers = sorted([c for c, is_anchor in rows if not is_anchor], key=lambda c: geo.stable("reserve", c))
    audit = tuple(newcomers[:n_audit])
    need(geo.commitment(audit) == expected_reserve, "unchanged-original-128-audit-reserve")
    pull = newcomers[n_audit:]
    ref = tuple(sorted(pull, key=reference_hash)[:n_ref])
    ref_set = set(ref)
    pool = tuple(c for c in pull if c not in ref_set)
    need(len(pool) == n_pool and len(set(old) | ref_set | set(audit) | set(pool)) == len(rows), "four-disjoint-fixed-inventory-roles")
    return Roles(old, ref, pool, audit)


def features(cases, geo):
    unit = []
    for c in cases:
        lens = geo.valid(c)
        need(np.isfinite(lens).all() and min(lens) > geo.CUT and c.width <= CEILINGS[-1], "original-no-degeneracy-and-cap256")
        unit.append((c.query_delta / lens[0], c.key_delta / lens[1]))
    return tuple(np.stack([v[i] for v in unit]) for i in range(2))


def grams(x, y, basis):
    px = x @ basis.T
    return x @ x.T, (px @ px.T) * (y @ y.T)


def target_greedy(geo, gram, anchor, pool, ref, labels, quota, cases, deadline):
    cols = pool + ref
    split = len(pool)
    anchor_conditional = geo.conditional(gram, anchor, cols)
    baseline_ref = float(np.diag(anchor_conditional)[split:].mean())
    objective = anchor_conditional.copy()
    remaining = quota.copy()
    active = set()
    chosen, gains, pivots = [], [], []
    maximum_update_error = 0.
    order = [geo.stable("selection", cases[k].component) for k in pool]
    for _ in range(sum(quota.values())):
        geo.limited(deadline)
        diagonal = np.diag(objective)[:split]
        need(np.isfinite(objective).all() and diagonal.min() >= -TOL and diagonal.max() <= 1 + TOL, "valid-conditional-reference-schur")
        per = np.square(objective[split:, :split]).mean(axis=0) / (geo.RIDGE + diagonal)
        possible = [p for p, i in enumerate(pool) if p not in active and remaining.get(labels[i], 0)]
        need(possible and np.isfinite(per).all(), "positive-quota-and-finite-preregistered-reference-scores")
        position = min(possible, key=lambda p: (-int(np.rint(per[p] * geo.ROUND)), order[p]))
        pivot = float(diagonal[position])
        value = float(per[position])
        before = float(np.diag(objective)[split:].mean())
        vector = objective[:, position].copy()
        objective -= np.outer(vector, vector) / (geo.RIDGE + pivot)
        observed = before - float(np.diag(objective)[split:].mean())
        maximum_update_error = max(maximum_update_error, abs(observed - value))
        record = pool[position]
        remaining[labels[record]] -= 1
        chosen.append(record)
        active.add(position)
        pivots.append(pivot)
        gains.append(value)
    need(not any(remaining.values()) and maximum_update_error < TOL, "fixed-quotas-and-rank-one-reference-gains")
    acquired = anchor + chosen
    l = np.linalg.cholesky(gram[np.ix_(acquired, acquired)] + geo.RIDGE * np.eye(len(acquired)))
    replay_pivots = np.diag(l)[len(anchor):] ** 2 - geo.RIDGE
    max_err = float(np.max(np.abs(replay_pivots - pivots)))
    need(max_err < TOL, "independent-reference-selector-pivots")
    independent = float(np.diag(geo.conditional(gram, acquired, ref)).mean())
    trace_error = abs((baseline_ref - independent) - sum(gains))
    need(trace_error < TOL, "independent-anchor-to-complete-reference-trace-telescope")
    for j in sorted({0, len(chosen) // 2, len(chosen) - 1}):
        q = geo.conditional(gram, anchor + chosen[:j], [chosen[j], *ref])
        direct = float(np.square(q[1:, 0]).mean() / (geo.RIDGE + q[0, 0]))
        need(abs(direct - gains[j]) < TOL, "independent-reference-target-gain-at-fixed-pivots")
    return chosen, {
        "fixed_target_direction_trace_telescope_error": trace_error, "maximum_one_step_reference_update_error": maximum_update_error,
        "maximum_independent_full_pivot_error": max_err, "starting_mean_reference_ridge_residual": baseline_ref,
        "ending_mean_reference_ridge_residual": independent, "independent_trace_gain_sum": sum(gains),
    }


def select(geo, role, cases, *, slots=261):
    """This callable cannot access the withheld audit contrasts."""
    start = perf_counter()
    deadline = start + geo.DEADLINE_S
    expected = role.anchor + role.reference + role.candidates
    need(tuple(c.component for c in cases) == expected and not any(c in role.audit for c in expected)
         and all(c.historical for c in cases[:len(role.anchor)]) and not any(c.historical for c in cases[len(role.anchor):]),
         "only-fixed-anchor-reference-and-candidate-inputs-before-selection")
    x, y = features(cases, geo)
    na, nr = len(role.anchor), len(role.reference)
    anchor, ref, pool = list(range(na)), list(range(na, na + nr)), list(range(na + nr, len(cases)))
    _, sig, right = np.linalg.svd(x[anchor], full_matrices=False)
    need(np.isfinite(sig).all() and sig[0] > 0, "fixed-anchor-projector-svd")
    basis = right[sig > sig[0] * geo.RELATIVE_RANK]
    projected = x @ basis.T
    masses = 1. - np.square(projected).sum(axis=1)
    need(np.isfinite(masses).all() and masses.min() >= -TOL and masses.max() <= 1 + TOL, "orthogonal-anchor-mass-range")
    bins = {}
    for i in pool:
        c = cases[i]
        ceiling = next(b for b in CEILINGS if c.width <= b)
        bins[i] = (*c.ordered_support_sizes, c.common, ceiling, min(3, int(masses[i].clip(0, 1) * 4)))
    counts = Counter(bins.values())
    capacity = {g: n-1 for g, n in counts.items()}
    if sum(capacity.values()) < slots:
        return None, {"decision": "same_reduced_pool_quota_capacity_miss", "matched_quota_capacity": sum(capacity.values())}
    quotas = geo.quota(capacity, slots)
    q, lift = grams(x, y, basis)
    selected = {"hash": geo.choose_hash(pool, bins, quotas, cases)}
    selected["raw_lift"], raw_checks = geo.choose_greedy(lift, anchor, pool, bins, quotas, cases, deadline)
    selected["reference_target"], tref_checks = target_greedy(geo, lift, anchor, pool, ref, bins, quotas, cases, deadline)
    commitments = {}
    for arm, picks in selected.items():
        need(len(picks) == len(set(picks)) == slots and set(picks) <= set(pool) and
             Counter(bins[i] for i in picks) == quotas, "same-reduced-pool-and-exact-all-arm-quota")
        commitments[arm] = geo.commitment([cases[i].component for i in picks])
    state = {
        "reference_case_count": nr, "candidate_pool_count": len(pool), "selected_slots": slots,
        "anchors": na, "fixed_anchor_basis_rank": len(basis), "matched_quota_strata_count": len(quotas),
        "candidate_strata_count": len(capacity), "matched_slots_capacity": sum(capacity.values()),
        "independent_exact_all_arm_quota_verified": True,
        "matched_quota_histogram_sha256": geo.commitment([list(key) + [num] for key, num in sorted(quotas.items())]),
        "selected_roster_commitment_sha256": commitments, "raw_lift_selected_checks": raw_checks,
        "target_selected_checks": tref_checks, "selection_seconds": perf_counter() - start,
        "sealed_before_audit_features": True,
    }
    return (selected, anchor, ref, x, y, basis, q, lift), state


def coupling(gram, reference, audit):
    cross = gram[np.ix_(reference, audit)]
    orig = np.diag(gram)
    sq = orig[reference, None] + orig[None, audit] - 2. * cross
    need(np.isfinite(sq).all() and sq.min() >= -TOL and sq.max() <= 4. + TOL, "finite-unit-ball-coupling-distances")
    available_left, available_right = set(range(len(reference))), set(range(len(audit)))
    sizes = []
    for i, j in sorted(np.ndindex(sq.shape), key=lambda pos: (sq[pos], *pos)):
        if i not in available_left or j not in available_right:
            continue
        sizes.append(float(np.sqrt(max(0, sq[i,j]))))
        available_left.remove(i)
        available_right.remove(j)
    need(not available_left and not available_right and len(sizes) == len(reference) == len(audit),
         "verified-complete-bijective-projected-lift-coupling")
    mean = float(np.mean(sizes))
    return {"paired_by_scope_only": True, "matched_points": len(sizes), "mean_projected_lift_distance": mean,
            "rms_projected_lift_distance": float(np.sqrt(np.mean(np.square(sizes)))),
            "maximum_projected_lift_distance": max(sizes), "anchor_to_arm_mean_gain_difference_bound": min(1., 2 * mean)}


def evaluate(geo, role, before, audit_cases, selection, state):
    need(selection is not None and tuple(c.component for c in audit_cases) == role.audit and
         not any(c.historical for c in audit_cases) and len(role.audit) == len(role.reference),
         "independent-original-audit-features-and-matched-uniform-reference")
    selected, anchor, ref, x, y, basis, old_q, old_lift = selection
    xa, ya = features(audit_cases, geo)
    full_q, lift = grams(np.vstack((x, xa)), np.vstack((y, ya)), basis)
    audit = list(range(len(before), len(before) + len(audit_cases)))
    need(np.allclose(full_q[:len(x), :len(x)], old_q, rtol=0, atol=1e-13) and
         np.allclose(lift[:len(x), :len(x)], old_lift, rtol=0, atol=1e-13), "unchanged-sealed-selection-kernel")
    paired = coupling(lift, ref, audit)
    base = {k: geo.diagnostics(geo.conditional(lift, anchor, ix))["mean"]
            for k, ix in (("reference", ref), ("audit", audit))}
    arms = {}
    for name, picked in selected.items():
        need(state["selected_roster_commitment_sha256"][name] == geo.commitment([before[i].component for i in picked]),
             "independent-audit-does-not-change-selection")
        roster = anchor + picked
        row = {
            "reference_projected_lift_residual": geo.diagnostics(geo.conditional(lift, roster, ref)),
            "audit_projected_lift_residual": geo.diagnostics(geo.conditional(lift, roster, audit)),
            "audit_query_residual": geo.diagnostics(geo.conditional(full_q, roster, audit)),
        }
        row["anchor_relative_reference_reduction"] = base["reference"] - row["reference_projected_lift_residual"]["mean"]
        row["anchor_relative_audit_reduction"] = base["audit"] - row["audit_projected_lift_residual"]["mean"]
        row["absolute_reference_audit_gain_gap"] = abs(row["anchor_relative_reference_reduction"] - row["anchor_relative_audit_reduction"])
        need(row["absolute_reference_audit_gain_gap"] <= paired["anchor_to_arm_mean_gain_difference_bound"] + TOL,
             "secondary-coupling-check-mean-gain-agrees-with-unit-ball-bound")
        active = [before[i] for i in roster]
        row["same_ordered_support_counts"] = [sum(c.ordered_support_sizes[b] for c in active) for b in (0, 1)]
        row["same_shared_support_count"] = sum(c.common for c in active)
        row["same_unfolded_exclusive_comparison_count"] = sum(
            (a.ordered_support_sizes[0] - a.common) * (a.ordered_support_sizes[1] - a.common) for a in active)
        row["exact_width_bin_counts"] = dict(sorted(Counter(next(b for b in CEILINGS if c.width <= b) for c in active).items()))
        row["total_case_count"] = len(active)
        row["total_endpoints"] = 2 * len(active)
        row["total_padded_candidate_capacity"] = 2 * sum(width * n for width, n in row["exact_width_bin_counts"].items())
        row["actual_unpadded_candidate_occurrences"] = 2 * sum(c.width for c in active)
        arms[name] = row
    fields = ("same_ordered_support_counts", "same_shared_support_count", "same_unfolded_exclusive_comparison_count",
              "exact_width_bin_counts", "total_case_count", "total_endpoints", "total_padded_candidate_capacity")
    need(all(arms[name][field] == arms["hash"][field] for name in arms for field in fields), "exact-matched-candidate-padding-and-arity-totals")
    raw = arms["raw_lift"]
    tref = arms["reference_target"]
    hashed = arms["hash"]
    effect = hashed["audit_projected_lift_residual"]["mean"] - tref["audit_projected_lift_residual"]["mean"]
    return {
        **state, "decision": "matched_fit_reserve_manipulation_met" if effect >= geo.EFFECT else "matched_fit_reserve_manipulation_missed",
        "registered_audit_effect_minimum": geo.EFFECT,
        "target_minus_hash_audit_residual_reduction": effect,
        "target_minus_raw_novelty_audit_residual_reduction": raw["audit_projected_lift_residual"]["mean"] - tref["audit_projected_lift_residual"]["mean"],
        "target_minus_hash_reference_residual_reduction": hashed["reference_projected_lift_residual"]["mean"] - tref["reference_projected_lift_residual"]["mean"],
        "target_minus_raw_novelty_reference_residual_reduction": raw["reference_projected_lift_residual"]["mean"] - tref["reference_projected_lift_residual"]["mean"],
        "target_vs_novelty_query_residual_difference_exceeds_002": abs(tref["audit_query_residual"]["mean"] - raw["audit_query_residual"]["mean"]) > geo.EFFECT,
        "original_audit_count": len(audit), "arm_details": arms, "coupling_secondary_only": paired,
        "selected_new_overlaps": {f"{a}_and_{b}": len(set(selected[a]) & set(selected[b])) for i,a in enumerate(selected) for b in list(selected)[i+1:]},
        "source_role": "fit", "training_or_fresh_outcome_claim": False,
    }
