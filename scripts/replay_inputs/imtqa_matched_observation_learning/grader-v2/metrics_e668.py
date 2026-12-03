"""Independent E668 equal-table grading and paired component bootstrap."""

from collections import Counter, defaultdict
from fractions import Fraction
import math

import numpy as np


GEOMETRY = {"banks": 74, "requests": 152, "candidate_occurrences": 6706, "gadgets": None}
COMPONENTS, DRAWS, SEED = 52, 20_000, 666_119
LANES = ("row_rivals", "column_rivals")
SCORE_ROLES = ("base", "row", "column", "mixed")
FLOOR = Fraction(1, 10)
TINY = Fraction(1, 10**6)
OUTCOMES = ("strict_row_lane", "strict_column_lane", "strict_both_lanes",
            "stable_complete_bank_top1", "stable_complete_bank_top5")


class GradeError(ValueError):
    """A bounded structural or arithmetic grade condition failed."""


def require(condition, reason):
    if not condition:
        raise GradeError("e668-" + reason)


def is_pin(token):
    return type(token) is str and len(token) == 64 and all(c in "0123456789abcdef" for c in token)


def merge_owner(candidate, keys, *, expected, components):
    banks = candidate["banks"]
    requests = candidate["requests"]
    handles = [b["bank"] for b in banks]
    names = [r["request"] for r in requests]
    positions = {name: i for i, name in enumerate(handles)}
    require(len(banks) == expected["banks"] == len(positions) and handles == sorted(handles)
            and all(is_pin(x) for x in handles) and len(requests) == expected["requests"]
            and len(keys) == len(requests) and names == sorted(set(names)) and all(is_pin(x) for x in names),
            "exact-sorted-complete-assessment-bank-and-request-roster")
    mapping, indices, support = {}, [], []
    occurrences = 0
    for request, row in zip(requests, keys, strict=True):
        require(type(row) is dict and set(row) == {"request", "component", "target", *LANES}
                and row["request"] == request["request"] and is_pin(row["component"]) and
                request["bank"] in positions, "exact-owner-key-and-opaque-bank-join")
        b = positions[request["bank"]]
        width = len(banks[b]["passages"])
        occurrences += width
        target = row["target"]
        require(type(target) is int and 0 <= target < width, "owner-target-ordinal-range")
        for lane in LANES:
            ids = row[lane]
            require(type(ids) is list and bool(ids)
                    and all(type(x) is int and 0 <= x < width and x != target for x in ids)
                    and ids == sorted(set(ids)), "exact-complete-original-lane-ordinals")
        require(not set(row[LANES[0]]) & set(row[LANES[1]])
                and mapping.setdefault(b, row["component"]) == row["component"],
                "disjoint-lanes-and-single-component-per-bank")
        indices.append(b)
        support.append((target, tuple(row[LANES[0]]), tuple(row[LANES[1]])))
    require(occurrences == expected["candidate_occurrences"] and len(mapping) == len(banks)
            and len(set(mapping.values())) == components, "exact-occurrence-and-project-component-denominators")
    return tuple(indices), tuple(mapping[i] for i in range(len(banks))), tuple(support)


def expand_score_fields(rows, candidates, encoded_atoms):
    named = [entry["bank"] for entry in candidates["banks"]]
    require(type(encoded_atoms) in (list, tuple) and len(encoded_atoms) == len(named)
            and len(rows) == len(candidates["requests"]), "exact-complete-encoded-and-score-rosters")
    bank_types = {bank: (len(entry["passages"]), atoms) for bank, entry, atoms in
                  zip(named, candidates["banks"], encoded_atoms, strict=True)}
    require(all(type(atoms) in (list, tuple) and len(atoms) == width
                and all(type(a) is int and a >= 0 for a in atoms) for width, atoms in bank_types.values()),
            "frozen-encoded-candidate-atoms-complete")
    packed = []
    for row, q in zip(rows, candidates["requests"], strict=True):
        require(type(row) is np.ndarray and row.dtype.str == "<f8"
                and row.shape == (len(SCORE_ROLES), bank_types[q["bank"]][0])
                and np.isfinite(row).all(), "finite-score-arm-and-complete-bank-width")
        atoms = bank_types[q["bank"]][1]
        first = {}
        for j, a in enumerate(atoms):
            if a in first:
                require(np.array_equal(row[:, first[a]], row[:, j]),
                        "identical-encoded-input-must-have-the-same-scores")
            else:
                first[a] = j
        packed.append(row)
    return tuple(packed)


def to_fraction(number):
    return Fraction.from_float(float(number))


def quantile(sorted_rows, prob):
    rank = prob * (len(sorted_rows) - 1)
    i = rank.numerator // rank.denominator
    weight = rank - i
    if weight == 0:
        return sorted_rows[i]
    return (1 - weight) * sorted_rows[i] + weight * sorted_rows[i + 1]


def scalar_record(value):
    return {"point": float(value), "exact": str(value)}


def pack_question(row, target, rivals_row, rivals_col):
    exact = [to_fraction(value) for value in row]
    gap_row = exact[target] - max(exact[i] for i in rivals_row)
    gap_col = exact[target] - max(exact[i] for i in rivals_col)
    # Counting predecessors exactly implements descending score, ascending native index.
    place = sum(score > exact[target] or (score == exact[target] and i < target)
                for i, score in enumerate(exact))
    outcome = (int(gap_row > 0), int(gap_col > 0), int(gap_row > 0 and gap_col > 0),
               int(place == 0), int(place < 5))
    residual_ties = tuple(sum(exact[target] == exact[i] for i in lane) for lane in (rivals_row, rivals_col))
    return outcome, (gap_row, gap_col), residual_ties


def measurements(rows, atoms, indices, support):
    n, arms = len(rows), len(SCORE_ROLES)
    scores = np.empty((n, arms, len(OUTCOMES)), dtype=np.int64)
    gaps = [[[], []] for _ in SCORE_ROLES]
    ties = np.zeros((arms, 2), dtype=np.int64)
    any_collision, gold_collision = 0, 0
    lane_collisions = [0, 0]
    duplicate_pairs = 0
    request_width_below_five = 0
    sum_centered_square = [Fraction(0) for _ in SCORE_ROLES]
    need_arms = range(arms)
    for j, (row, bank, (target, one, two)) in enumerate(zip(rows, indices, support, strict=True)):
        keys = atoms[bank]
        request_width_below_five += len(keys) < 5
        multiplicities = Counter(keys)
        copies = sum(x*(x-1)//2 for x in multiplicities.values())
        any_collision += copies > 0
        duplicate_pairs += copies
        gold = keys[target]
        gold_collision += multiplicities[gold] > 1
        lane_collisions[0] += any(keys[i] == gold for i in one)
        lane_collisions[1] += any(keys[i] == gold for i in two)
        original = [to_fraction(v) for v in row[0]]
        for a in need_arms:
            results, lane_gap, tied = pack_question(row[a], target, one, two)
            scores[j, a] = results
            for d in range(2):
                gaps[a][d].append(lane_gap[d])
                ties[a, d] += tied[d]
            residual = [to_fraction(x) - y for x, y in zip(row[a], original, strict=True)]
            mean = sum(residual) / len(residual)
            sum_centered_square[a] += sum((x-mean)**2 for x in residual) / len(residual)
    table_collision = sum(len(set(values)) != len(values) for values in atoms)
    return scores, gaps, ties, {
        "banks_with_an_encoded_duplicate": table_collision,
        "queries_with_an_encoded_duplicate_anywhere": any_collision,
        "duplicate_ordinal_pairs_counted_per_question": duplicate_pairs,
        "queries_with_gold_encoded_alias_anywhere": gold_collision,
        "queries_with_gold_encoded_alias_in_row_lane": lane_collisions[0],
        "queries_with_gold_encoded_alias_in_column_lane": lane_collisions[1],
        "query_banks_shorter_than_five": request_width_below_five,
    }, [math.sqrt(float(x/n)) for x in sum_centered_square]


def table_rates(rows, indices, total_tables):
    result = []
    by_table = [[] for _ in range(total_tables)]
    for row, bank in zip(rows, indices, strict=True):
        by_table[bank].append(row)
    for table in by_table:
        require(bool(table), "no-empty-table-in-complete-assessment")
        result.append(tuple(Fraction(sum(map(int, column)), len(table)) for column in zip(*table, strict=True)))
    return tuple(result), tuple(map(len, by_table))


def paired_component_statistics(table, bank_components, *, draws=DRAWS):
    """Equal-table estimands with entire selected components retained on every draw."""
    # First table in the already sealed opaque bank order fixes component order.
    groups = defaultdict(list)
    for i, component in enumerate(bank_components):
        groups[component].append(i)
    n_groups, n_tables = len(groups), len(table)
    count = len(table[0])
    totals = [sum((t[j] for t in table), Fraction()) for j in range(count)]
    sums = [tuple(sum((table[t][j] for t in members), Fraction()) for j in range(count))
            for members in groups.values()]
    sizes = [len(members) for members in groups.values()]
    gen = np.random.Generator(np.random.PCG64(SEED))
    sampled = gen.integers(n_groups, size=(draws, n_groups), dtype=np.int64)

    common = math.lcm(*(x.denominator for s in sums for x in s))
    numerators = [[int(x * common) for x in v] for v in sums]
    bound = max(abs(x) for values in numerators for x in values) * n_groups
    fit_int = bound <= np.iinfo(np.int64).max
    as_arr = np.asarray(numerators, dtype=np.int64 if fit_int else object)
    weights = np.asarray(sizes, dtype=np.int64)[sampled].sum(axis=1)
    values = as_arr[sampled].sum(axis=1)
    points = [x / n_tables for x in totals]
    res = []
    for j in range(count):
        samples = sorted(Fraction(int(z), int(n) * common) for z, n in zip(values[:, j], weights, strict=True))
        low, high = quantile(samples, Fraction(1, 40)), quantile(samples, Fraction(39, 40))
        res.append((points[j], low, high))
    # Fixed empirical weighting sensitivities, unrelated to bootstrap availability.
    component_weighted = sum((s[0] / n for s, n in zip(sums, sizes, strict=True)), Fraction()) / n_groups
    leave = [(totals[0] - s[0]) / (n_tables - n)
             for s, n in zip(sums, sizes, strict=True) if n < n_tables]
    diagnostic = {
        "component_table_count_histogram": {
            str(k): v for k, v in sorted(Counter(sizes).items())},
        "minimum_resampled_table_instances": int(np.min(weights)),
        "maximum_resampled_table_instances": int(np.max(weights)),
        "equal_component_primary_sensitivity": scalar_record(component_weighted),
        "leave_one_component_out_primary_range": [float(min(leave)), float(max(leave))] if leave else None,
    }
    return tuple(res), diagnostic


def detailed_results(row_results, gaps, ties, table_indices, n_tables):
    values, _ = table_rates(row_results.reshape(len(row_results), -1), table_indices, n_tables)
    means = [sum((r[i] for r in values), Fraction()) / n_tables for i in range(len(values[0]))]
    rows = {}
    for arm, name in enumerate(SCORE_ROLES):
        cell = {}
        for j, outcome in enumerate(OUTCOMES):
            successes = int(row_results[:, arm, j].sum())
            cell[outcome] = {
                "questions_successful": successes,
                "questions": len(row_results),
                "equal_table_accuracy": scalar_record(means[arm*len(OUTCOMES)+j]),
            }
        for lane in range(2):
            values = gaps[arm][lane]
            ordered = sorted(values)
            by_table = defaultdict(list)
            for index, margin in zip(table_indices, values, strict=True):
                by_table[index].append(margin)
            avg = sum((sum(x) / len(x) for x in by_table.values()), Fraction()) / n_tables
            cell[LANES[lane] + "_worst_margin"] = {
                "mean_equal_table": scalar_record(avg),
                "question_p05": scalar_record(quantile(ordered, Fraction(1, 20))),
                "question_p25": scalar_record(quantile(ordered, Fraction(1, 4))),
                "worst_margin_exact_zero": sum(x == 0 for x in values),
                "worst_margin_within_1e-6_of_zero": sum(abs(x) <= TINY for x in values),
                "individual_rival_exact_ties": int(ties[arm, lane]),
            }
        rows[name] = cell
    return rows


def analyze(candidates, rows, keys, encoded_atoms, *, expected=GEOMETRY, components=COMPONENTS, draws=DRAWS):
    indices, groups, support = merge_owner(candidates, keys, expected=expected, components=components)
    scores, gaps, ties, collision, dose = measurements(rows, encoded_atoms, indices, support)
    base, row, col, mix = scores.transpose(1, 0, 2)
    in_row = row[:, 0] - col[:, 0]
    in_col = col[:, 1] - row[:, 1]
    contrasts = {
        "lane_interaction": in_row + in_col,
        "row_matching_minus_column_trained_in_row_lane": in_row,
        "column_matching_minus_row_trained_in_column_lane": in_col,
        "row_matching_minus_anchor_in_row_lane": row[:, 0] - base[:, 0],
        "column_matching_minus_anchor_in_column_lane": col[:, 1] - base[:, 1],
        "column_control_minus_anchor_in_row_lane": col[:, 0] - base[:, 0],
        "row_control_minus_anchor_in_column_lane": row[:, 1] - base[:, 1],
        "mixed_minus_anchor_in_row_lane": mix[:, 0] - base[:, 0],
        "mixed_minus_anchor_in_column_lane": mix[:, 1] - base[:, 1],
    }
    table, table_widths = table_rates(np.column_stack(tuple(contrasts.values())), indices, expected["banks"])
    effects, sensitivity = paired_component_statistics(table, groups, draws=draws)
    estimates = {}
    for key, (p, lower, upper) in zip(contrasts, effects, strict=True):
        estimates[key] = scalar_record(p) | {"paired_95": [float(lower), float(upper)],
                                                 "paired_95_exact": [str(lower), str(upper)]}
    p, lower, _ = effects[0]
    require(-2 <= p <= 2, "registered-interaction-range")
    if p < FLOOR:
        decision = "below-registered-magnitude"
    elif lower <= 0:
        decision = "imprecise-at-registered-confidence"
    else:
        decision = "practical-positive"
    return {
        "geometry": expected,
        "components": components,
        "rows_retained": expected["requests"],
        "primary": estimates["lane_interaction"] | {
            "threshold": "1/10",
            "positive": p >= FLOOR and lower > 0,
            "decision": decision,
        },
        "paired_lane_contrasts": {k: v for k, v in estimates.items() if k != "lane_interaction"},
        "arm_outcomes": detailed_results(scores, gaps, ties, indices, expected["banks"]),
        "encoding_collision_census": collision,
        "held_centered_residual_rms": dict(zip(SCORE_ROLES, dose, strict=True)),
        "geometry_sensitivity": sensitivity | {
            "table_question_count_histogram": {str(k): v for k, v in sorted(Counter(table_widths).items())},
            "question_equal_weight_primary_sensitivity": scalar_record(Fraction(int(contrasts["lane_interaction"].sum()), len(rows))),
        },
        "bootstrap": {"draws": draws, "rng": "PCG64", "seed": SEED, "paired_components": components,
                      "cluster_order": "first-canonical-bank", "component_sampling": "with_replacement",
                      "weight": "equal_table_with_draw_specific_table_denominator",
                      "quantile_type": "two-sided-linear-percentile"},
    }
