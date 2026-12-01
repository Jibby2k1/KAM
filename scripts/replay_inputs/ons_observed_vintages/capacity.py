#!/usr/bin/env python3
"""Exact original-row retention diagnostics and independent tiny enumeration."""
from collections import Counter
from itertools import combinations, product


def lookup(rows, keep, semantic_cutoff, knowledge_cutoff):
    for index in range(semantic_cutoff, -1, -1):
        _, released, value = rows[index]
        if index in keep and released <= knowledge_cutoff:
            return value
    return None


def lookup_direct(rows, keep, semantic_cutoff, knowledge_cutoff):
    eligible = [
        index for index, (_, released, _) in enumerate(rows)
        if index in keep and index <= semantic_cutoff and released <= knowledge_cutoff
    ]
    return rows[max(eligible)][2] if eligible else None


def grid(rows, keep, semantic_cutoffs, knowledge, reader=lookup):
    return tuple(reader(rows, keep, i, k) for i in semantic_cutoffs for k in knowledge)


def agreement(reference, candidate):
    result = Counter({"queries": len(reference)})
    for ref, pred in zip(reference, candidate, strict=True):
        result["known"] += ref is not None
        result["unavailable"] += ref is None
        result["correct"] += ref == pred
        result["correct_known"] += ref is not None and ref == pred
        result["wrong_available_value"] += ref is not None and pred is not None and ref != pred
        result["false_absence"] += ref is not None and pred is None
        result["false_presence"] += ref is None and pred is not None
    return dict(result)


def compare(rows, months, knowledge):
    if rows != sorted(rows) or any(value is None for _, _, value in rows):
        raise ValueError("rows must have dense sorted identity and present payload")
    keys = [(m, k) for m, k, _ in rows]
    if len(keys) != len(set(keys)) or set(m for m, _, _ in rows) - set(months):
        raise ValueError("ambiguous semantic identity or month")
    if set(k for _, k, _ in rows) - set(knowledge):
        raise ValueError("knowledge grid omits an observed release")

    full = set(range(len(rows)))
    every_prefix = tuple(range(-1, len(rows)))
    ends = tuple(max((i for i, row in enumerate(rows) if row[0] <= m), default=-1) for m in months)
    whole_months = (-1, *ends)
    one_clock = {i for i, (_, _, value) in enumerate(rows) if i == 0 or value != rows[i - 1][2]}
    if grid(rows, full, every_prefix, knowledge[-1:]) != grid(rows, one_clock, every_prefix, knowledge[-1:]):
        raise ValueError("one-clock final-known invariant failed")

    prev = [None] * len(knowledge)
    mandatory = set()
    by_month = {}
    for index, (month, released, value) in enumerate(rows):
        by_month.setdefault(month, []).append(index)
        updated = [value if released <= cutoff else before for cutoff, before in zip(knowledge, prev, strict=True)]
        if updated != prev:
            mandatory.add(index)
        prev = updated
    # Independent necessity and safe-removal check using each row's own prefix and all other original rows.
    for index in full:
        full_i = grid(rows, full, (index,), knowledge, lookup_direct)
        without_i = grid(rows, full - {index}, (index,), knowledge, lookup_direct)
        if (full_i != without_i) != (index in mandatory):
            raise ValueError("all-prefix necessity witness mismatch")
    if grid(rows, mandatory, every_prefix, knowledge) != grid(rows, full, every_prefix, knowledge, lookup_direct):
        raise ValueError("all-prefix subset failed exact replay")

    whole_keep = set()
    previous = -1
    whole_optima = 1
    ambiguous_months = 0
    for month, end in zip(months, ends, strict=True):
        group = by_month.get(month, [])
        before = {i for i in full if i <= previous}
        goal = grid(rows, full, (end,), knowledge, lookup_direct)
        for size in range(len(group) + 1):
            ties = [
                subset for subset in combinations(group, size)
                if grid(rows, before.union(subset), (end,), knowledge, lookup_direct) == goal
            ]
            if ties:
                break
        if not ties:
            raise ValueError("whole-month search should always have full solution")
        whole_keep.update(ties[0])
        whole_optima *= len(ties)
        ambiguous_months += len(ties) > 1
        previous = end
    full_coarse = grid(rows, full, whole_months, knowledge, lookup_direct)
    if grid(rows, whole_keep, whole_months, knowledge) != full_coarse or not len(whole_keep) <= len(mandatory):
        raise ValueError("whole-month subset failed exact replay")
    report = {
        "source_rows": len(rows),
        "one_clock_retained": len(one_clock),
        "all_row_prefix_minimum_retained": len(mandatory),
        "whole_month_minimum_retained": len(whole_keep),
        "whole_month_number_of_minimum_subsets": whole_optima,
        "whole_month_ambiguous_local_minima": ambiguous_months,
        "adjacent_semantic_reversed_release": sum(a[1] > b[1] for a, b in zip(rows, rows[1:])),
        "one_clock_over_all_row_prefixes": agreement(
            grid(rows, full, every_prefix, knowledge, lookup_direct), grid(rows, one_clock, every_prefix, knowledge)
        ),
        "one_clock_over_whole_months": agreement(full_coarse, grid(rows, one_clock, whole_months, knowledge)),
        "exact_all_row_prefix_queries": len(every_prefix) * len(knowledge),
        "exact_whole_month_queries": len(whole_months) * len(knowledge),
    }
    return report, mandatory, whole_keep


def fixture():
    histories = 0
    # Three months, both source releases, absent cells possible. Payload 0 stays distinct from None.
    stamps = list(product(range(3), range(2)))
    for assignment in product((None, 0, 1), repeat=len(stamps)):
        rows = [(*stamp, value) for stamp, value in zip(stamps, assignment, strict=True) if value is not None]
        report, mandatory, whole_keep = compare(rows, (0, 1, 2), (-1, 0, 1))
        full = set(range(len(rows)))
        prefixes = tuple(range(-1, len(rows)))
        whole = (-1, *(max((i for i, r in enumerate(rows) if r[0] <= m), default=-1) for m in range(3)))
        full_prefix = grid(rows, full, prefixes, (-1, 0, 1), lookup_direct)
        full_whole = grid(rows, full, whole, (-1, 0, 1), lookup_direct)
        all_minima = []
        coarse_minima = []
        for n in range(len(rows) + 1):
            for candidate in combinations(full, n):
                keep = set(candidate)
                if (not all_minima or len(all_minima[0]) == n) and (
                    grid(rows, keep, prefixes, (-1, 0, 1), lookup_direct) == full_prefix
                ):
                    all_minima.append(keep)
                if (not coarse_minima or len(coarse_minima[0]) == n) and (
                    grid(rows, keep, whole, (-1, 0, 1), lookup_direct) == full_whole
                ):
                    coarse_minima.append(keep)
        if all_minima != [mandatory] or whole_keep not in coarse_minima:
            raise ValueError("independent global search changed exact minima")
        if len(coarse_minima) != report["whole_month_number_of_minimum_subsets"]:
            raise ValueError("independent global search changed ambiguity count")
        histories += 1
    return {"generated_histories": histories, "global_subset_oracle_passed": True, "none_is_distinct": True}


if __name__ == "__main__":
    import json

    print(json.dumps(fixture(), sort_keys=True))
