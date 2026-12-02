"""Owner-only FinQA E424 support, exclusivity and blocking diagnostics."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import evaluate_finqa as parent


STUDY = "kam-finqa-twin-diagnostics-e427-v1"
E424_AGGREGATE = "683da9bb9baa64a98f7b7dc38ff81da34f517464aa0f64111b457b1697e29df0"
E424_SOURCE = "c328d12b292cc0b9657a2ee9788c4996b7491fa7cccda82c7003d3e6718136ed"
EPS = (0.0, 1e-7, 1e-6, 1e-5)
NAMES = parent.METHODS + ("bm25",)
SELECTORS = {name: [i for i, (method, _) in enumerate(parent.RANK_ROWS) if method == name]
             for name in parent.METHODS}
SELECTORS["bm25"] = [len(parent.RANK_ROWS)]
JOINT = ("neither", "strict_only", "complete_only", "joint")
SIGNS = ("loss", "tie", "win")
BLOCKERS = ("complete", "rivals_alone", "background_alone", "either_alone", "both_needed", "over_budget")
TYPES = ("same_type", "cross_type")
ORDINARY_METRIC_KEYS = ("recall@3", "recall@5", "complete@3", "complete@5")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(frozen=True)
class Cutoff:
    code: int
    rivals: int
    background: int
    tied_score: bool
    cutoff_exists: bool

    @property
    def complete(self):
        return self.code == 0


def cutoff(scores, target, rival=()):
    """Compute the ordinal-aware exact worst-support boundary and two obstructions."""
    needed = frozenset(target)
    villains = frozenset(rival)
    require(needed and not (needed & villains) and min(needed | villains) >= 0
            and max(needed | villains) < len(scores), "invalid-cutoff-membership")
    g = len(needed)
    if g > 3:
        return Cutoff(5, 0, 0, False, False)
    order = lambda i: (-float(scores[i]), int(i))
    worst = max(needed, key=order)
    all_others = sorted((i for i in range(len(scores)) if i not in needed), key=order)
    before = [i for i in all_others if order(i) < order(worst)]
    rivals = sum(i in villains for i in before)
    background = len(before) - rivals
    capacity = 3 - g
    complete = len(before) <= capacity
    boundary = all_others[capacity] if len(all_others) > capacity else None
    require(complete == (boundary is None or order(worst) < order(boundary)),
            "cutoff-threshold-identity")
    tied = bool(boundary is not None and scores[worst] == scores[boundary])
    if complete:
        mechanism = 0
    elif rivals > capacity:
        mechanism = 3 if background > capacity else 1
    else:
        mechanism = 2 if background > capacity else 4
    return Cutoff(mechanism, rivals, background, tied, boundary is not None)


def type_projection(lines, offsets):
    kinds = np.empty(int(offsets[-1]), dtype=np.int8)
    n = len(offsets) - 1
    observed = 0
    for ordinal, line in enumerate(lines):
        require(ordinal < n, "type-projection-excess-rows")
        record = json.loads(line)
        require(set(record) == {"ordinal", "question", "candidates"} and type(record["ordinal"]) is int
                and record["ordinal"] == ordinal and type(record["candidates"]) is list, "type-row-schema")
        start, end = offsets[ordinal:ordinal + 2]
        require(len(record["candidates"]) == end - start, "type-inventory-shape")
        for local, candidate in enumerate(record["candidates"]):
            require(type(candidate["ordinal"]) is int and candidate["ordinal"] == local
                    and candidate["kind"] in {"text", "table"}
                    and (candidate["zone"] == "table") == (candidate["kind"] == "table"),
                    "type-ordinal-or-enum")
            kinds[start + local] = candidate["kind"] == "table"
        observed += 1
    require(observed == n, "type-projection-missing-rows")
    return kinds


def slot_slices(indptr):
    return [slice(a, b) for a, b in zip(indptr[:-1], indptr[1:], strict=True)]


def compute_blocks(scores, ranks, slots, gold, pairs, ordinary_complete):
    n_arm, n_row = ordinary_complete.shape
    status = np.zeros((n_arm, n_row), dtype=np.int8)
    ties = np.zeros_like(status, dtype=bool)
    boundaries = np.zeros_like(ties)
    rival_count = np.zeros_like(status, dtype=np.int16)
    background_count = np.zeros_like(rival_count)
    rivals = {a: gold[b] - gold[a] for a, b in pairs} | {b: gold[a] - gold[b] for a, b in pairs}
    for qi, slot in enumerate(slots):
        for arm in range(n_arm):
            result = cutoff(scores[arm, slot], gold[qi], rivals.get(qi, ()))
            actual = gold[qi] <= set(ranks[arm, slot][:3])
            require(result.complete == actual == bool(ordinary_complete[arm, qi]), "top-three-full-rank-replay")
            status[arm, qi] = result.code
            ties[arm, qi] = result.tied_score
            boundaries[arm, qi] = result.cutoff_exists
            rival_count[arm, qi] = result.rivals
            background_count[arm, qi] = result.background
    return status, ties, boundaries, rival_count, background_count


def exclusive_arrays(scores, slots, gold, pairs, kinds):
    pairs_by_trial, types_by_trial, relative = [], [], []
    for a, b in pairs:
        x, y = sorted(gold[a] - gold[b]), sorted(gold[b] - gold[a])
        require(bool(x) and bool(y), "twin-exclusive-empty")
        types_a, types_b = kinds[slots[a]], kinds[slots[b]]
        require(np.array_equal(types_a, types_b) and len(gold[a]) == len(gold[b])
                and 1 <= len(gold[a]) <= 3 and Counter(types_a[x]) == Counter(types_a[y]),
                "twin-identical-types-and-exclusive-cardinality")
        differences, same_type, minima = [], [], []
        for q, own, rival, types in ((a, x, y, types_a), (b, y, x, types_b)):
            local = scores[:, slots[q]].astype(np.float64)
            diffs = (local[:, own, None] - local[:, None, rival]).reshape(len(scores), -1)
            span = np.ptp(local, axis=1)
            require(np.isfinite(diffs).all() and np.isfinite(span).all(), "exclusive-finite-float64")
            relatives = np.divide(diffs, span[:, None], out=np.zeros_like(diffs), where=span[:, None] > 0.)
            require(np.array_equal(np.sign(relatives), np.sign(diffs)), "normalization-changed-exact-sign")
            differences.append(relatives)
            minima.append(relatives.min(axis=1))
            same_type.append((types[own, None] == types[None, rival]).ravel())
        pairs_by_trial.append(np.concatenate(differences, axis=1))
        flags = np.concatenate(same_type)
        require(flags.any(), "type-only-obstruction-missing-witness")
        types_by_trial.append(flags)
        relative.append(np.minimum(*minima))
    return pairs_by_trial, types_by_trial, np.stack(relative, axis=1)


def state_matrix(old, new, size):
    a, b = np.broadcast_arrays(old, new)
    require(a.shape == b.shape and (a >= 0).all() and (b >= 0).all()
            and (a < size).all() and (b < size).all(), "transition-state-range")
    return np.bincount((a * size + b).ravel(), minlength=size * size).reshape(size, size)


def transition_rows(states, categories, true_ids):
    matrices = [state_matrix(states[0], states[i], len(categories)) for i in true_ids]
    return {"order": categories, "seed_matrices": [m.tolist() for m in matrices],
            "sum_matrix": sum(matrices).tolist()}


def joint_decomposition(joint_transitions):
    out = []
    for matrix in joint_transitions["seed_matrices"]:
        records = {}
        for sign, transitions in (("gains", [matrix[0][3], matrix[1][3], matrix[2][3]]),
                                  ("losses", matrix[3][:3])):
            records[sign] = dict(zip(("both_bits_changed", "C_changed_R_stayed_true",
                                      "R_changed_C_stayed_true"), transitions, strict=True))
        records["net_joint_cases"] = sum(records["gains"].values()) - sum(records["losses"].values())
        require(records["net_joint_cases"] == sum(r[3] for r in matrix) - sum(matrix[3]),
                "joint-transition-marginal")
        out.append(records)
    totals = {key: {sub: sum(r[key][sub] for r in out) for sub in out[0][key]}
              for key in ("gains", "losses")}
    return {"by_seed": out, "total_across_seed_twins": totals | {
        "net_joint_cases": sum(s["net_joint_cases"] for s in out)}}


def collect_exclusive_comparisons(diffs, same, methods, true_ids):
    markers = np.concatenate(same)
    matrix = np.concatenate(diffs, axis=1)
    out = {}
    for name, flag in zip(TYPES, (markers, ~markers), strict=True):
        numbers = matrix[:, flag]
        sign = np.sign(numbers).astype(np.int8) + 1
        eps = {
            str(e): np.stack([(numbers < -e).sum(axis=1), (np.abs(numbers) <= e).sum(axis=1),
                              (numbers > e).sum(axis=1)], axis=1)
            for e in EPS
        }
        out[name] = {
            "comparisons_per_arm": int(flag.sum()),
            "sign_order": SIGNS,
            "by_method_seed_signed_counts": {
                method: {threshold: rr[arms].tolist() for threshold, rr in eps.items()}
                for method, arms in methods.items()
            },
            "frozen_cosine_to_true_exact_sign_transition": transition_rows(sign, SIGNS, true_ids),
        }
    return out


def changed_strict_types(r_exact, diffs, same, true_ids):
    failure_types = np.empty(r_exact.shape, dtype=np.int8)
    for ij, (row, flag) in enumerate(zip(diffs, same, strict=True)):
        failure_types[:, ij] = ((row[:, flag] <= 0).any(axis=1).astype(np.int8)
                                + 2 * (row[:, ~flag] <= 0).any(axis=1).astype(np.int8))
    require(np.array_equal(failure_types == 0, r_exact), "strict-failure-type-partition")
    labels = ("same_type_only", "cross_type_only", "both_types")
    out = []
    for i in true_ids:
        loss = r_exact[0] & ~r_exact[i]
        gain = ~r_exact[0] & r_exact[i]
        out.append({"new_failures": dict(zip(labels, np.bincount(failure_types[i, loss], minlength=4)[1:].tolist())),
                    "removed_failures": dict(zip(labels, np.bincount(failure_types[0, gain], minlength=4)[1:].tolist()))})
    return {"by_seed": out, "sum_over_seed_twins": {
        lane: {name: sum(row[lane][name] for row in out) for name in labels}
        for lane in ("new_failures", "removed_failures")}}


def score_report(metrics, groups, methods):
    require(bool(metrics), "empty-score-report")
    size = len(groups)
    boot = parent.ClusterBootstrap(groups) if len(set(groups)) > 1 else None
    return {
        "units": size,
        "components": len(set(groups)),
        "per_method_seed_unit_sums": {
            metric: {name: values[indices].sum(axis=1).tolist() for name, indices in methods.items()}
            for metric, values in metrics.items()},
        "per_method_pooled_unit_means": {
            metric: {name: float(values[indices].mean()) if size else None for name, indices in methods.items()}
            for metric, values in metrics.items()},
        "true_against_each_control_paired": {
            metric: {name: None if boot is None else boot.interval(
                values[methods["true"]].astype(np.float64) - values[indices])
                for name, indices in methods.items() if name != "true"}
            for metric, values in metrics.items()},
    }


def cutoff_summary(status, ties, has_boundary, rival_count, background_count, methods):
    return {
        "status_order": BLOCKERS,
        "seed_counts_by_method": {name: [np.bincount(status[i], minlength=len(BLOCKERS)).tolist()
                                          for i in indices] for name, indices in methods.items()},
        "seed_count_no_competing_boundary": {name: ((~has_boundary[indices]) & (status[indices] == 0)).sum(axis=1).tolist()
                                              for name, indices in methods.items()},
        "seed_exact_score_boundary_tie": {name: {
            "complete_by_ordinal": (ties[indices] & (status[indices] == 0)).sum(axis=1).tolist(),
            "blocked_by_ordinal": (ties[indices] & (status[indices] != 0)).sum(axis=1).tolist()}
            for name, indices in methods.items()},
        "seed_total_rows_ahead_of_worst_support_by_role": {
            name: {"rival_exclusive": rival_count[indices].sum(axis=1).tolist(),
                   "other": background_count[indices].sum(axis=1).tolist()}
            for name, indices in methods.items()},
    }


def type_controls(kinds, offsets, gold, pairs):
    controls = ("table_first", "text_first", "type_equal")
    scores = np.stack((kinds, -kinds, np.zeros_like(kinds)), axis=0)
    ranks = parent.rank_rows(scores, offsets)
    ordinary = parent.row_metrics(offsets, ranks, gold)
    twins = parent.twin_metrics(scores, offsets, gold, pairs, ordinary["complete@3"])
    a, b = np.asarray(pairs).T
    complete = ordinary["complete@3"][:, a] * ordinary["complete@3"][:, b]
    require(not twins["twin_strict_exclusive"].any() and not twins["twin_strict_and_complete@3"].any(),
            "type-only-impossibility")
    slots = slot_slices(offsets)
    for i, j in pairs:
        require(np.array_equal(scores[:, slots[i]], scores[:, slots[j]]), "type-only-score-invariance")
    return {key: {name: float(vals[i].sum()) for i, name in enumerate(controls)}
            for key, vals in {
                **ordinary, **twins, "both_complete@3": complete}.items()}


def replay_e424(parent_receipt, ordinary, twins):
    for name, calculated in (("ordinary", ordinary), ("twin", twins)):
        require(set(calculated) == set(parent_receipt[name]["scores"]), "immutable-baseline-metric-roster")
        for metric, vals in calculated.items():
            for method, indices in SELECTORS.items():
                expected = parent_receipt[name]["scores"][metric][method]["row_score_sums_by_seed"]
                require(np.allclose(vals[indices].sum(axis=1), expected, rtol=0., atol=2e-12),
                        "immutable-baseline-method-seed-numerator")


def diagnostics(scores, indptr, ranks, gold, components, pairs, kinds, methods, parent_receipt=None):
    slots, true_ids = slot_slices(indptr), methods["true"]
    ordinary = parent.row_metrics(indptr, ranks, gold)
    twin = parent.twin_metrics(scores, indptr, gold, pairs, ordinary["complete@3"])
    if parent_receipt is not None:
        replay_e424(parent_receipt, ordinary, twin)
    all_unique = {i for pair in pairs for i in pair}
    require(len(all_unique) == 2 * len(pairs), "disjoint-twin-row-roster")
    a, b = np.asarray(pairs).T
    target_groups = [components[i] for i in a]
    c = (ordinary["complete@3"][:, a] * ordinary["complete@3"][:, b]).astype(bool)
    r = twin["twin_strict_exclusive"].astype(bool)
    j = twin["twin_strict_and_complete@3"].astype(bool)
    require(np.array_equal(c & r, j), "twin-joint-intersection")
    state = 2 * c.astype(np.int8) + r
    transitions = transition_rows(state, JOINT, true_ids)
    exit_rates = joint_decomposition(transitions)

    diffs, same, relative = exclusive_arrays(scores, slots, gold, pairs, kinds)
    require(np.array_equal(relative > 0., r), "strict-exclusive-float64-replay")
    robust = {f"strict_relative_epsilon_{e}": (relative > e).astype(np.float64) for e in EPS}
    wins = np.stack([(dd > 0).mean(axis=1) for dd in diffs], axis=1)
    cross_available = [i for i, flags in enumerate(same) if (~flags).any()]
    within = {}
    for name, is_same in ((TYPES[0], True), (TYPES[1], False)):
        per_trial = [(diffs[i][:, same[i] == is_same] > 0).mean(axis=1) for i in cross_available]
        within[name] = np.stack(per_trial, axis=1) if per_trial else np.empty((len(scores), 0))
    paired_within = dict(within)
    paired_within["cross_type_minus_same_type_win_fraction"] = within[TYPES[1]] - within[TYPES[0]]
    twin_notes = {"both_complete@3": c, "strict_exclusive": r, "strict_and_complete@3": j,
                  "minimum_endpoint_range_normalized_margin": relative,
                  "within_twin_exclusive_comparison_win_fraction": wins, **robust}

    status, tie, bound, rivals, background = compute_blocks(scores, ranks, slots, gold, pairs, ordinary["complete@3"])
    endpoint_ids = np.asarray(pairs).ravel()
    endpoints = tuple(metric[:, endpoint_ids] for metric in (status, tie, bound, rivals, background))
    primary_ordinary = {name: ordinary[name] for name in ORDINARY_METRIC_KEYS}
    mask = [len(g) <= 3 for g in gold]
    ordinary_state = np.where((status > 0) & (status < 5), 2, status)
    return {
        "ordinary_full_panel": score_report(primary_ordinary, components, methods),
        "ordinary_cutoff": cutoff_summary(ordinary_state, tie, bound, np.zeros_like(rivals), rivals + background, methods),
        "ordinary_three_slot_eligible_rows": sum(mask),
        "ordinary_over_three_slot_rows": len(gold) - sum(mask),
        "twin_full_panel": score_report(twin_notes, target_groups, methods),
        "twin_joint_transition_frozen_cosine_to_true": transitions,
        "twin_joint_change_decomposition": exit_rates,
        "twin_endpoint_cutoff": cutoff_summary(*endpoints, methods),
        "twin_endpoint_cutoff_frozen_cosine_to_true": transition_rows(endpoints[0], BLOCKERS, true_ids),
        "twin_exclusive_comparison_census": collect_exclusive_comparisons(diffs, same, methods, true_ids),
        "twin_strict_change_by_failure_type": changed_strict_types(r, diffs, same, true_ids),
        "twins_within_query_paired_type_sensitivity": score_report(
            paired_within, [target_groups[i] for i in cross_available], methods),
        "type_only_control_exact_numerators": type_controls(kinds, indptr, gold, pairs),
    }


def owner(args):
    require(parent.digest(args.e424_aggregate) == E424_AGGREGATE
            and parent.digest(Path(parent.__file__)) == E424_SOURCE, "pinned-e424-parent")
    upstream = json.loads(args.e424_aggregate.read_bytes())
    require(upstream["study"] == "e424-finqa-native-owner-support-v1"
            and upstream["dense_rank_receipt_sha256"] == args.rank_pin
            and upstream["lexical_rank_receipt_sha256"] == args.lexical_pin
            and upstream["selection_seal_sha256"] == args.selection_pin
            and upstream["evaluation_source_sha256"] == E424_SOURCE
            and upstream["reported_outcomes_aggregate_only"] is True
            and upstream["program_answer_keys_opened"] is False, "e424-owner-chains")
    scores, offsets, ranks = parent.read_release(args)
    source = parent.source(args.projection)
    gold, components, pairs = parent.native_keys(args.projection, source, offsets)
    expected = upstream["denominator"]
    require(len(gold) == len(components) == expected["questions"] == 883
            and len(set(components)) == expected["report_components"] == 224
            and len(pairs) == expected["twins"] == 123
            and len({components[a] for a, b in pairs}) == expected["twin_report_components"] == 99,
            "original-denominator")
    wire_pin = source["artifacts"]["blind-wire.jsonl"]
    require(wire_pin == "5ddf9db8db8771430e999140a47faab339bf692b2b2a7922881075601c87759b",
            "e424-type-source-cas")
    with parent.private_pin(args.projection / "owner-private" / "blind-wire.jsonl", wire_pin).open() as stream:
        kinds = type_projection(stream, offsets)
    result = diagnostics(scores, offsets, ranks, gold, components, pairs, kinds, SELECTORS, upstream)
    package = {"study": STUDY, "parent_aggregate_sha256": E424_AGGREGATE, "parent_source_sha256": E424_SOURCE,
               "implementation_sha256": parent.digest(Path(__file__)), "protocol_sha256": parent.digest(
                   Path(__file__).with_name("PROSPECTIVE_E427.md")),
               "source_sha256": parent.SOURCE, "rank_sha256": args.rank_pin, "lexical_sha256": args.lexical_pin,
               "selection_sha256": args.selection_pin, "scope": "post_hoc_same_e424_development_panel",
               "bootstrap_draws": parent.DRAWS, "bootstrap_seed": parent.BOOTSTRAP, "fit_seeds": parent.SEEDS,
               "e424_all_method_seed_ordinary_and_twin_replayed": True, "reports_aggregate_only": True,
               "answer_key_predictions_or_model_weights_opened": False, "denominator": expected}
    print(parent.sealed_json(args.output, package | result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("e424-aggregate", "rank-receipt", "rank-data", "lexical-receipt", "lexical-data",
                 "selection", "projection", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("rank-pin", "lexical-pin", "selection-pin"):
        p.add_argument("--" + name, required=True)
    args = p.parse_args()
    try:
        owner(args)
    except (ValueError, KeyError, OSError, TypeError, OverflowError):
        print("E427 stopped on an owner custody, source geometry or replay assertion")
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
