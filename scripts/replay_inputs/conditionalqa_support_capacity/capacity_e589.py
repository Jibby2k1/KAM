"""E514 bounded support proposals with E583's exact raw witness as incumbent."""

from fractions import Fraction
from time import perf_counter

import numpy as np


PHASES = (("frontier", 128), ("slack", 192))
BASELINE_CERT_SECONDS = 140
WINNER_CERT_SECONDS = 140


def need(condition, reason):
    if not condition:
        raise ValueError("e589-" + reason)


def metric_parity(parent, independent):
    fields = {
        "exact_raw_strict_pairs": parent["positive_counts"]["raw_strict"],
        "exact_stable_full_support_complete5_pairs": parent["positive_counts"]["both_complete_at_5"],
        "exact_raw_strict_and_complete5_pairs": parent["positive_counts"]["raw_strict_and_both_complete_at_5"],
        "source_cardinality_eligible_pairs": parent["both_support_sets_fit_at_5"],
        "exact_stable_full_support_complete5_endpoints": parent["endpoint_complete_at_5"],
        "exact_zero_margin_endpoints": parent["exact_raw_zero_margin_endpoints"],
        "exact_minimum_endpoint_margin": parent["exact_raw_minimum_gap"],
        "pairs": parent["pairs"],
        "endpoints": parent["endpoints"],
    }
    need(all(independent[key] == value for key, value in fields.items()),
         "independent_e514_e583_exact_metric_agreement")


def complete_mask(panel, scores, core, stop, *, full_sort=False):
    complete = []
    for twin, (pair_scores, supports) in enumerate(zip(scores.values, panel.supports, strict=True)):
        if twin % 8 == 0:
            core.old.exact.live(stop)
        flags = []
        for values, gold in zip(pair_scores, supports, strict=True):
            valid_gold = set(gold)
            order = lambda j: (-values[j], j)
            worst_gold = max(map(order, gold))
            blockers = sum(order(j) < worst_gold for j in range(len(values)) if j not in valid_gold)
            included = len(gold) <= core.TOP_K and blockers <= core.TOP_K - len(gold)
            if full_sort:
                ordered = sorted(range(len(values)), key=order)[:core.TOP_K]
                need(included == valid_gold.issubset(ordered), "independent_pairwise_stable_topk_membership")
            flags.append(included)
        complete.append(all(flags))
    return tuple(complete)


def background(scores, gold, top_k, mode, frontier):
    gold_set = set(gold)
    values = sorted((j for j in range(len(scores)) if j not in gold_set), key=lambda j: (-scores[j], j))
    if mode == "frontier":
        return values[:frontier]
    need(mode == "slack" and len(gold) <= top_k and len(scores) > top_k,
         "slack_requires_eligible_wider_than_topk")
    return values[top_k - len(gold):]


def support_scorer(panel, core):
    class SupportScorer(core.Scorer):
        def weights(self, baseline_float, baseline_exact, *, mode):
            if mode == "raw":
                return super().weights(baseline_float, baseline_exact, mode=mode)
            endpoints = [(twin, slot) for twin in self.eligible if len(self.banks[twin]) > core.TOP_K
                         for slot in range(2)]
            signs = np.zeros(len(self.groups), dtype=np.float64)
            weights = np.zeros_like(signs)
            anchors = np.zeros(len(self.query), dtype=np.float64)
            for twin, slot in endpoints:
                endpoint = 2 * twin + slot
                first = int(self.starts[endpoint])
                gold = self.panel.supports[twin][slot]
                negative = background(baseline_exact.values[twin][slot], gold, core.TOP_K, mode, core.FRONTIER)
                need(gold and negative, "nonempty_margins_for_included_endpoint")
                p, n = first + np.asarray(gold), first + np.asarray(negative)
                signs[p], signs[n] = 1., -1.
                weights[p], weights[n] = 1. / (2 * len(endpoints) * len(p)), 1. / (2 * len(endpoints) * len(n))
                anchors[endpoint] = 0.5 * (min(baseline_float[p]) + max(baseline_float[n]))
            need(np.isclose(weights.sum(), float(bool(endpoints)), rtol=0., atol=1e-12),
                 "equal_total_support_weight")
            return core.Weights(signs, weights, anchors)
    return SupportScorer(panel)


def certified(panel, source, wire, previous, parent, core, stop):
    scores = source.scores(wire, stop)
    independent = core.grade(panel, scores, stop, full_sort=True)
    certificate = parent.exact_candidate(panel, wire, core.old.exact, core.old.inherited, stop)
    metric_parity(certificate, independent)
    mask = complete_mask(panel, scores, core, stop, full_sort=True)
    need(sum(mask) == independent["exact_stable_full_support_complete5_pairs"], "exact_mask_count")
    if previous is not None:
        need(all(not a or b for a, b in zip(previous, mask, strict=True)), "every_incumbent_delivery_retained")
    return independent, certificate, mask, scores


def run(twins, historical, parent, core, *, dense_limit=None):
    exact, raw, dense = core.old.exact, core.old.inherited, core.old
    _, panel, occurrences = parent.panels(twins, exact, raw)
    try:
        prior_w, prior_search = parent.proposal(panel, dense, exact, perf_counter() + parent.SOLVE_SEC,
                                               parent.DENSE if dense_limit is None else dense_limit)
        need(prior_w is not None, "finite_e583_raw_proposal_replay")
        wire0 = exact.residual_wire(prior_w)
        stop = perf_counter() + BASELINE_CERT_SECONDS
        source = core.ExactSource(panel, stop)
        baseline, base_certificate, original_mask, exact0 = certified(panel, source, wire0, None, parent, core, stop)
    except exact.Budget as error:
        raise ValueError("e589-e583_incumbent_replay_clock") from error
    need(base_certificate["certifies_all_pairs"]["raw_strict"], "baseline_every_raw_pair_verified")
    if historical is not None:
        need(historical == {"status": "exact_full_roster_certificate", **base_certificate},
             "exact_registered_parent_certificate_replay")
    result = {
        "candidate_occurrences": occurrences, "raw_constraints": panel.m, "baseline_search": prior_search,
        "baseline": baseline, "baseline_parent_certificate": base_certificate,
        "historical_exact_certificate_replayed": historical is not None,
        "historical_residual_commitment_available": False,
        "baseline_residual_sha256": wire0[2], "baseline_residual_denominator": wire0[1],
        "selected_residual_sha256": wire0[2], "selected_residual_denominator": wire0[1],
        "proposals": {}, "blends": [], "selection": "e583-regenerated-incumbent",
        "status": "no_exact_improvement_in_fixed_search",
        "final": baseline, "final_parent_certificate": base_certificate,
        "incumbent_complete_pairs_retained": sum(original_mask),
        "exact_winner_source_replay": True,
    }
    if baseline["full_target_met"]:
        result["status"] = "baseline_already_all_cardinality_eligible"
        return result
    w0 = np.asarray(wire0[0], dtype=np.float64) / wire0[1]
    scorer = support_scorer(panel, core)
    baseline_float = scorer.forward(w0)
    current = w0
    proposals = {}
    for phase, calls in PHASES:
        phase_stop = perf_counter() + core.PHASE_SECONDS
        objective = core.Objective(scorer, w0, baseline_float, exact0, phase)
        candidate, note = core.proposal(objective, current, calls, phase_stop)
        result["proposals"][phase] = note
        if candidate is not None:
            current = candidate
            proposals[phase] = candidate

    best, best_wire, best_note = sum(original_mask), wire0, None
    best_metrics, best_mask = baseline, original_mask
    stop = perf_counter() + core.CERT_SECONDS
    try:
        for phase, _ in PHASES:
            if phase not in proposals:
                continue
            try:
                candidate_wire = exact.residual_wire(proposals[phase])
            except ValueError as error:
                if str(error) != "e501-bounded-fp64-to-exact-int64-quantization":
                    raise
                result["proposals"][phase]["fixed_dyadic_quantization_stop"] = True
                continue
            trial_scores = source.scores(candidate_wire, stop)
            for step in core.BLEND_NUMERATORS:
                mixed = core.exact_blend_scores(exact0, trial_scores, step, stop)
                record = core.grade(panel, mixed, stop, full_sort=False)
                mask = complete_mask(panel, mixed, core, stop)
                retained = sum(a and b for a, b in zip(original_mask, mask, strict=True))
                need(sum(mask) == record["exact_stable_full_support_complete5_pairs"], "trial_mask_count")
                trial = {
                    "proposal": phase, "blend": str(Fraction(step, core.BLEND_DENOMINATOR)),
                    "raw_strict_pairs": record["exact_raw_strict_pairs"], "complete_pairs": sum(mask),
                    "joint_pairs": record["exact_raw_strict_and_complete5_pairs"],
                    "incumbent_complete_pairs_retained": retained,
                }
                all_raw = record["all_pairs_raw_strict_exact_witness"]
                trial["eligible"] = all_raw and retained == sum(original_mask)
                result["blends"].append(trial)
                if trial["eligible"] and sum(mask) > best:
                    try:
                        mixed_wire = core.exact_blend_wire(wire0, candidate_wire, step)
                    except ValueError as error:
                        if str(error) != "e514-blend-int64-witness-hash-bound":
                            raise
                        trial["integer_wire_commitment_unresolved"] = True
                        continue
                    best, best_wire, best_note = sum(mask), mixed_wire, trial
                    best_metrics, best_mask = record, mask
    except exact.Budget:
        result["trial_certificate_clock_stop"] = True

    if best_note is None:
        return result
    try:
        final, parent_check, final_mask, _ = certified(panel, source, best_wire, original_mask, parent, core,
                                                       perf_counter() + WINNER_CERT_SECONDS)
    except exact.Budget:
        result["status"] = "incumbent_retained_winner_replay_clock_stop"
        return result
    need(final == best_metrics and final_mask == best_mask and final["all_pairs_raw_strict_exact_witness"],
         "exact_blend_replayed_from_one_final_residual")
    result.update({
        "status": "strict_capacity_improvement_exact",
        "selection": best_note,
        "final": final,
        "final_parent_certificate": parent_check,
        "selected_residual_sha256": best_wire[2],
        "selected_residual_denominator": best_wire[1],
    })
    return result
