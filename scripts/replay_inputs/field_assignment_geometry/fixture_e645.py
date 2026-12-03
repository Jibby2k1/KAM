"""Exact generated algebra and geometry checks. This script performs no fit."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
import random

N = 32
MISSING = 32
FIT_DISTANCES = frozenset(range(1, 5))
DEV_DISTANCES = frozenset((5, 6))
HELD_DISTANCES = frozenset(range(10, 15))
QUARTET_OFFSETS = (0, 7, 15, 23)
PANEL_SEEDS = (645013, 645031, 645043, 645057, 645069, 645083, 645097, 645109)


def distance(a, b):
    difference = abs(a - b)
    return min(difference, N - difference)


def edges(distances):
    return {(a, b) for a, b in combinations(range(N), 2) if distance(a, b) in distances}


def ordered(matrix, query, key):
    (a, b), (r, c) = query, key
    return matrix[a, r] + matrix[b, c]


def symmetrized(matrix, query, key):
    return (ordered(matrix, query, key) + ordered(matrix, query, key[::-1])) / 2


def grid(symbols):
    return tuple(product(symbols, repeat=2))


def audit_question(matrix, query, bank):
    others = [cell for cell in bank if cell != query]
    true = ordered(matrix, query, query)
    margin = true - max(ordered(matrix, query, cell) for cell in others)
    transpose_margin = true - ordered(matrix, query, query[::-1])
    assert symmetrized(matrix, query, query) == symmetrized(matrix, query, query[::-1])
    assert all(symmetrized(matrix, query, cell) == symmetrized(matrix, query[::-1], cell)
               for cell in bank)
    return margin, transpose_margin


def stream(seed, domain):
    value = sha256(f"kam-e645-v1|{seed}|{domain}".encode("ascii")).digest()
    return random.Random(int.from_bytes(value, "big"))


def physical_panels(matrix, held, quartets):
    passed = 0
    for seed in PANEL_SEEDS:
        query_ids = list(range(N + 1))
        key_ids = list(range(N + 1, 2 * (N + 1)))
        stream(seed, "query").shuffle(query_ids)
        stream(seed, "key").shuffle(key_ids)
        assert not set(query_ids) & set(key_ids)
        weights = {(query_ids[i], key_ids[j]): value for (i, j), value in matrix.items()}
        rng = stream(seed, "layouts")
        for group in sorted(held) + quartets:
            for _ in range(2):
                rows, cols = list(group), list(group)
                rng.shuffle(rows)
                rng.shuffle(cols)
                bank = [(key_ids[r], key_ids[c]) for r, c in product(rows, cols)]
                for a, b in (group[:2], group[:2][::-1]):
                    query = (query_ids[a], query_ids[b])
                    target = (key_ids[a], key_ids[b])
                    rival = target[::-1]
                    assert ordered(weights, query, target) - max(ordered(weights, query, k)
                                                                   for k in bank if k != target) == 8
                    assert symmetrized(weights, query, target) == symmetrized(weights, query, rival)
                    assert ordered(weights, query[::-1], rival) - max(ordered(weights, query[::-1], k)
                                                                        for k in bank if k != rival) == 8
                    passed += 1
    return passed


def generated():
    fit, dev, held = map(edges, (FIT_DISTANCES, DEV_DISTANCES, HELD_DISTANCES))
    assert len(fit) == 128 and len(dev) == 64 and len(held) == 160
    assert not (fit & dev or fit & held or dev & held)
    quartets = [tuple((i + offset) % N for offset in QUARTET_OFFSETS) for i in range(N)]
    assert len({tuple(sorted(group)) for group in quartets}) == 32
    expanded_edges = {tuple(sorted(pair)) for group in quartets for pair in combinations(group, 2)}
    assert {distance(*pair) for pair in expanded_edges} == {7, 8, 9, 15, 16}
    assert not expanded_edges & (fit | dev | held)

    # Matrix entries are integer multiples of log(2)/9. At each fit edge
    # the direct score contrast is log(2), so exp(-gap) is exactly 1/2.
    degrees = {i: sum(i in edge for edge in fit) for i in range(N)}
    assert set(degrees.values()) == {8}
    matrix = {(i, j): F(0) for i, j in product(range(N + 1), repeat=2)}
    for i, d in degrees.items():
        matrix[i, i] = F(d)
    for a, b in fit:
        matrix[a, b] = matrix[b, a] = F(-1)
    lambda_times_unit = F(1, 3 * len(fit))
    grad = {key: value * lambda_times_unit for key, value in matrix.items()}
    exact_partitions = 0
    for a, b in sorted(fit):
        for first, second in ((a, b), (b, a)):
            target = (first, second)
            bank = grid((a, b))
            gold_score = ordered(matrix, target, target)
            relative = {}
            # Check the integral exponent explicitly and use rational powers only.
            for cell in bank:
                exponent = (ordered(matrix, target, cell) - gold_score) / 9
                assert exponent.denominator == 1
                relative[cell] = F(2) ** exponent.numerator
            row_factor = sum(relative[r, second] for r in (a, b))
            col_factor = sum(relative[first, c] for c in (a, b))
            assert sum(relative.values()) == row_factor * col_factor == F(9, 4)
            # Independent full-softmax gradient. Each mirror has half the
            # table weight, and each listed cell contributes both fields.
            for r, c in bank:
                cell = (r, c)
                mass = (relative[cell] / sum(relative.values()) - int(cell == target)) / (2 * len(fit))
                grad[first, r] += mass
                grad[second, c] += mass
            exact_partitions += 1
    assert set(grad.values()) == {0}

    complete_pairs = 0
    for a, b in sorted(held):
        for query in ((a, b), (b, a)):
            bank = grid((a, b))
            assert audit_question(matrix, query, bank) == (8, 16)
            assert audit_question(matrix, query, bank[::-1]) == (8, 16)
        complete_pairs += 1

    complete_expanded = 0
    for a, b, c, d in quartets:
        bank = grid((a, b, c, d))
        for query in ((a, b), (b, a)):
            other = [cell for cell in bank if cell != query]
            assert sum(sum(x == y for x, y in zip(query, cell)) == 1 for cell in other) == 6
            assert sum(sum(x == y for x, y in zip(query, cell)) == 0 for cell in other) == 9
            assert audit_question(matrix, query, bank) == (8, 16)
            assert audit_question(matrix, query, bank[::-1]) == (8, 16)
        complete_expanded += 1

    def all_fit_logits(weights):
        return [ordered(weights, query, cell) for a, b in sorted(fit)
                for query in ((a, b), (b, a)) for cell in grid((a, b))]

    a, b = min(held)
    alternative = dict(matrix)
    alternative[a, b] = alternative[b, a] = F(9)
    native = all_fit_logits(matrix)
    assert native == all_fit_logits(alternative)
    for query in ((a, b), (b, a)):
        result = audit_question(alternative, query, grid((a, b)))
        assert result == (-2, -2)
        assert ordered(alternative, query, query[::-1]) == 18
    assert sum(v * v for v in alternative.values()) > sum(v * v for v in matrix.values())

    zero_exposure = 0
    for a in range(N):
        assert audit_question(matrix, (a, MISSING), grid((a, MISSING))) == (0, 8)
        assert audit_question(matrix, (MISSING, a), grid((a, MISSING))) == (0, 8)
        zero_exposure += 1
    return {
        "generated_only": True, "fit_performed": False, "fit_graph_tables": len(fit),
        "exact_symbolic_log2_stationarity_partitions": exact_partitions,
        "development_tables": len(dev), "held_recombined_pairs_checked": complete_pairs,
        "held_4x4_families_checked": complete_expanded,
        "held_4x4_one_field_distractors_per_query": 6,
        "fixed_renamed_and_relaid_panels": len(PANEL_SEEDS),
        "physical_held_query_layouts_checked": physical_panels(matrix, held, quartets),
        "exact_all_fit_logits_unchanged_under_reversal": len(native),
        "zero_exposure_reciprocal_pass_but_full_bank_tie": zero_exposure,
        "passed": True,
    }


if __name__ == "__main__":
    print(json.dumps(generated(), sort_keys=True, separators=(",", ":")))
