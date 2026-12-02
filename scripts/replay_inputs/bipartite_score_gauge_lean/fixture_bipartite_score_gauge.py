"""Exact finite observation-graph and fixed-width score fixtures."""
from collections import deque
from fractions import Fraction
from itertools import combinations, product
import json
from random import Random


def gauge_flags(edges, source):
    adjacent = [[] for _ in range(6)]
    for q, k in edges:
        adjacent[q].append(3 + k)
        adjacent[3 + k].append(q)
    reached = {source}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v in adjacent[u]:
            if v not in reached:
                reached.add(v)
                queue.append(v)
    return reached


def rank_one_from_observed(edges, source_q):
    """Reconstruct connected scores by propagating only observed edge products."""
    adjacent = [[] for _ in range(6)]
    for (q, k), score in edges.items():
        adjacent[q].append((3 + k, score))
        adjacent[3 + k].append((q, score))
    values = {source_q: Fraction(1)}
    queue = deque([source_q])
    while queue:
        u = queue.popleft()
        for v, product_value in adjacent[u]:
            next_value = product_value / values[u]
            if v in values:
                assert values[v] == next_value
            else:
                values[v] = next_value
                queue.append(v)
    return values


def dot(q, k):
    return sum(a * b for a, b in zip(q, k))


def project(x, rows):
    return tuple(dot(x, w) for w in rows)


def main():
    q_factors = tuple(Fraction(n, d) for n, d in ((2, 3), (-3, 7), (4, 5)))
    k_factors = tuple(Fraction(n, d) for n, d in ((5, 2), (-7, 3), (11, 13)))
    all_pairs = tuple(product(range(3), repeat=2))
    full_scores = {(q, k): q_factors[q] * k_factors[k] for q, k in all_pairs}
    connected = disconnected = opposite_rankings = 0
    for mask in range(1 << len(all_pairs)):
        observed = {pair: full_scores[pair] for i, pair in enumerate(all_pairs) if mask >> i & 1}
        for query in range(3):
            vertices = gauge_flags(observed, query)
            recovery = rank_one_from_observed(observed, query)
            assert set(recovery) == vertices
            q_flipped = tuple(-x if i in vertices else x for i, x in enumerate(q_factors))
            k_flipped = tuple(-x if 3 + i in vertices else x for i, x in enumerate(k_factors))
            for (q, k), score in observed.items():
                assert q_flipped[q] * k_flipped[k] == score
            for key in range(3):
                actual = full_scores[(query, key)]
                transformed = q_flipped[query] * k_flipped[key]
                if 3 + key in vertices:
                    assert recovery[3 + key] == actual == transformed
                    connected += 1
                else:
                    assert transformed == -actual != actual
                    disconnected += 1
            for left, right in combinations(range(3), 2):
                if 3 + left not in vertices and 3 + right not in vertices:
                    a = full_scores[(query, left)] - full_scores[(query, right)]
                    b = q_flipped[query] * (k_flipped[left] - k_flipped[right])
                    assert a != 0 and b == -a
                    opposite_rankings += 1

    rng = Random(603041)
    width_three_pairs = 0
    for _ in range(128):
        q_map = tuple(tuple(rng.randint(-8, 8) for i in range(6)) for d in range(3))
        k_map = tuple(tuple(rng.randint(-8, 8) for i in range(6)) for d in range(3))
        q_other = tuple(tuple(-w if i >= 3 else w for i, w in enumerate(row)) for row in q_map)
        k_other = tuple(tuple(-w if i >= 3 else w for i, w in enumerate(row)) for row in k_map)
        for a, b in product(range(2), repeat=2):
            q = tuple(rng.randint(-8, 8) if i // 3 == a else 0 for i in range(6))
            k = tuple(rng.randint(-8, 8) if i // 3 == b else 0 for i in range(6))
            v = dot(project(q, q_map), project(k, k_map))
            z = dot(project(q, q_other), project(k, k_other))
            assert z == (v if a == b else -v)
            width_three_pairs += 1

    q0, q1, keys = ((1, 1), (1, 0)), ((1, -1), (1, 0)), ((1, 0), (1, 1))
    assert [dot(a, b) for a, b in product(q0, keys)] == [1, 2, 1, 1]
    assert [dot(a, b) for a, b in product(q1, keys)] == [1, 0, 1, 1]
    rectangle_cases = 0
    for a, b, c, d in product(q_factors, repeat=4):
        assert (a*c)*(b*d)/(b*c) == a*d
        rectangle_cases += 1
    a, b, c, d0, d1 = 1, 0, 0, 1, -1
    assert (a*c, b*c, b*d0) == (a*c, b*c, b*d1) == (0, 0, 0)
    assert (a*d0, a*d1) == (1, -1)
    probability_cases = tuple(Fraction(i, 64) for i in range(65))
    for p in probability_cases:
        assert (p + (1 - p)) / 2 == Fraction(1, 2)
        assert (p / 3 + (1 - p) / 3) / 2 == Fraction(1, 6)
    print(json.dumps({
        "exact_bipartite_graphs": 1 << len(all_pairs),
        "connected_rank_one_score_checks": connected,
        "disconnected_opposite_rank_one_score_checks": disconnected,
        "disconnected_strict_two_candidate_reversals": opposite_rankings,
        "shared_width_three_supported_exact_scores": width_three_pairs,
        "width_two_connected_opposite_rank": True,
        "nonzero_middle_quotient_cases": rectangle_cases,
        "connected_zero_factor_counterexample": True,
        "binary_probability_and_abstention_cases": len(probability_cases),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
