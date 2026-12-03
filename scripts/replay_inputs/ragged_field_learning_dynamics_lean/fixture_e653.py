"""Exact feedback and source-role fixtures. No model, network, or native input."""

from fractions import Fraction as F
from itertools import product
import json

SYMBOLS = (0, 1)
CELLS = tuple(product(SYMBOLS, repeat=2))
INITIAL = tuple(F(0) for _ in CELLS)
QUIET_CASE = ((0, 1), ((0, 1), (0, 0)))
CONTRAST_CASE = ((0, 1), ((0, 1), (1, 1)))
RAGGED_HELD = ((0, 1), (0, 0), (1, 1))


def index(i, j):
    return 2 * i + j


def cell_score(matrix, query, cell):
    return sum(matrix[index(q, k)] for q, k in zip(query, cell))


def apply_update(matrix, retain, gain):
    return tuple(retain * old + delta for old, delta in zip(matrix, gain, strict=True))


def exact_entropy_gain(matrix, case):
    """Matrix coordinates use log(2) units and the physical rate is log(2)."""
    query, bank = case
    base = cell_score(matrix, query, query)
    weights = {}
    for cell in bank:
        delta = cell_score(matrix, query, cell) - base
        assert delta.denominator == 1
        weights[cell] = F(2) ** delta.numerator
    total = sum(weights.values())
    counts = [F(0) for _ in CELLS]
    for q, k in zip(query, query):
        counts[index(q, k)] += 1
    for cell, weight in weights.items():
        for q, k in zip(query, cell):
            counts[index(q, k)] -= weight / total
    return tuple(counts)


def actual_toy():
    first = apply_update(INITIAL, F(1, 2), exact_entropy_gain(INITIAL, QUIET_CASE))
    assert first == (0, 0, -F(1, 2), F(1, 2))
    repeated = apply_update(first, F(1, 2), exact_entropy_gain(first, QUIET_CASE))
    contrast = apply_update(first, F(1, 2), exact_entropy_gain(first, CONTRAST_CASE))
    assert repeated == (0, 0, -F(7, 12), F(7, 12))
    assert contrast == (F(1, 2), -F(1, 2), -F(1, 4), F(1, 4))
    query = QUIET_CASE[0]
    target, wrong_second, wrong_first = RAGGED_HELD
    for state in (first, repeated):
        assert cell_score(state, query, target) == cell_score(state, query, wrong_first)
        assert cell_score(state, query, target) > cell_score(state, query, wrong_second)
    assert all(cell_score(contrast, query, target) > cell_score(contrast, query, cell)
               for cell in (wrong_second, wrong_first))

    boundary = apply_update(first, F(0), exact_entropy_gain(first, CONTRAST_CASE))
    overshoot = apply_update(first, -F(1, 2), exact_entropy_gain(first, CONTRAST_CASE))
    assert boundary == (F(1, 2), -F(1, 2), 0, 0)
    assert overshoot == (F(1, 2), -F(1, 2), F(1, 4), -F(1, 4))
    assert cell_score(boundary, query, target) == cell_score(boundary, query, wrong_second)
    assert cell_score(overshoot, query, target) < cell_score(overshoot, query, wrong_second)
    return {
        "true_entropy_two_step_rate": "log(2)",
        "true_entropy_exact_profiles": 4,
        "matched_appearance_repeat_ties": True,
        "new_discrimination_strict_on_ragged_bank": True,
        "unit_decay_forgets_exactly": True,
        "negative_retention_reverses_rank": True,
    }


def all_cases():
    return [(query, tuple(k for bit, k in enumerate(CELLS) if mask & (1 << bit)))
            for query in CELLS for mask in range(1, 1 << len(CELLS))
            if mask & (1 << CELLS.index(query))]


def synthetic_drives(case):
    """Arbitrary positive rational masses to exercise the exact signed-drive law."""
    query, bank = case
    weights = {k: F(CELLS.index(k) + 1, 3) for k in bank}
    total = sum(weights.values())
    drive = [F(0) for _ in CELLS]
    for r, c in zip(query, query):
        drive[index(r, c)] += 1
    for cell, weight in weights.items():
        for r, c in zip(query, cell):
            drive[index(r, c)] -= weight / total
    return tuple(drive)


def actually_observed(case):
    query, bank = case
    used = {(a, b) for cell in bank for a, b in zip(query, cell) if a != b}
    return {a for a, _ in used}, used


def finite_replay():
    cases = all_cases()
    checks = 0
    trajectory_sign_checks = 0
    strict_persistence_checks = 0
    for batches in product(cases, repeat=2):
        current = INITIAL
        active, cross = set(), set()
        successful = set()
        for age in range(3):
            if age:
                batch = batches[age - 1]
                retention = (F(2, 3), F(3, 4))[age - 1]
                current = apply_update(current, retention, synthetic_drives(batch))
                activated, observed = actually_observed(batch)
                active.update(activated)
                cross.update(observed)
            for coord in CELLS:
                coefficient = current[index(*coord)]
                if coord[0] == coord[1]:
                    assert coefficient >= 0 and (coefficient > 0) == (coord[0] in active)
                else:
                    assert coefficient <= 0 and (coefficient < 0) == (coord in cross)
                trajectory_sign_checks += 1
            for query, bank in cases:
                targets = all(cell_score(current, query, query) > cell_score(current, query, k)
                              for k in bank if k != query)
                hits = all(any(a in active and a != b for a, b in zip(query, k))
                           for k in bank if k != query)
                assert targets == hits
                if (query, bank) in successful:
                    assert targets
                    strict_persistence_checks += 1
                if targets:
                    successful.add((query, bank))
                checks += 1
    return {"synthetic_two_batch_histories": len(cases)**2,
            "age_specific_coordinate_sign_checks": trajectory_sign_checks,
            "age_specific_held_hitting_checks": checks,
            "age_to_age_strict_success_persistence_checks": strict_persistence_checks}


if __name__ == "__main__":
    print(json.dumps({"generated_only": True, "checkpoint_or_native_data_used": False,
                      **actual_toy(), **finite_replay()}, sort_keys=True, separators=(",", ":")))
