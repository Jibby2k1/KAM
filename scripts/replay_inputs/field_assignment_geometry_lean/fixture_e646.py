"""Exact generated checks without floating point, private records, or fitting."""
from fractions import Fraction
from itertools import combinations, product
import json

F = Fraction


def check_partitions():
    count = 0
    positive = tuple(map(F, (1, 2, 3, 4)))
    for m, n in product(range(1, 4), repeat=2):
        for u in product(positive, repeat=m):
            for v in product(positive, repeat=n):
                terms = {(i, j): a * b for i, a in enumerate(u) for j, b in enumerate(v)}
                total = sum(terms.values())
                assert total == sum(u) * sum(v)
                for (i, j), weight in terms.items():
                    assert weight / total == (u[i] / sum(u)) * (v[j] / sum(v))
                    count += 1
    # The same formula with the sixth slot omitted is not equal to the product.
    u, v = (F(2), F(3)), (F(1), F(5), F(7))
    incomplete = sum(u[i] * v[j] for i, j in product(range(2), range(3)) if (i, j) != (1, 2))
    assert incomplete == sum(u) * sum(v) - 21
    return count


def score(matrix, query, candidate):
    return matrix[query[0], candidate[0]] + matrix[query[1], candidate[1]]


def check_regular_graphs():
    graphs, gradients, candidates, held_reversals, missing = 0, 0, 0, 0, 0
    for n in range(2, 6):
        symbols = tuple(range(n))
        full_graph = tuple(combinations(symbols, 2))
        for present in product((False, True), repeat=len(full_graph)):
            edges = {edge for edge, showing in zip(full_graph, present) if showing}
            degrees = {i: sum(i in edge for edge in edges) for i in symbols}
            positive = {d for d in degrees.values() if d}
            if len(positive) != 1:
                continue
            d = positive.pop()
            graphs += 1
            # Matrix units are log(2)/(d+1), and the effective ridge times
            # that unit is 1/3. Exposures need not cover all vertices.
            matrix = {(i, j): F(degrees[i] if i == j else -int(tuple(sorted((i, j))) in edges))
                      for i, j in product(symbols, repeat=2)}
            gradient = {key: val / 3 for key, val in matrix.items()}
            fit_logits = {}
            for a, b in edges:
                for q in ((a, b), (b, a)):
                    bank = tuple(product((a, b), repeat=2))
                    q_scores = {k: score(matrix, q, k) for k in bank}
                    fit_logits[q] = q_scores
                    exponents = {k: (v - q_scores[q]) / (d + 1) for k, v in q_scores.items()}
                    assert all(v.denominator == 1 for v in exponents.values())
                    exact_exp = {k: F(2) ** v.numerator for k, v in exponents.items()}
                    for k, exp in exact_exp.items():
                        delta = (exp / sum(exact_exp.values()) - int(k == q)) / 2
                        gradient[q[0], k[0]] += delta
                        gradient[q[1], k[1]] += delta
            assert set(gradient.values()) == {0}
            gradients += len(gradient)

            for a, b in combinations(symbols, 2):
                if degrees[a] and degrees[b]:
                    for q in ((a, b), (b, a)):
                        for other in product(symbols, repeat=2):
                            if other != q:
                                assert score(matrix, q, q) > score(matrix, q, other)
                                candidates += 1
                    if (a, b) not in edges:
                        altered = dict(matrix)
                        altered[a, b] = altered[b, a] = F(d + 1)
                        for q, lane in fit_logits.items():
                            for k, recorded in lane.items():
                                assert score(altered, q, k) == recorded
                        for q in ((a, b), (b, a)):
                            for k in product((a, b), repeat=2):
                                if k != q[::-1]:
                                    assert score(altered, q, q[::-1]) > score(altered, q, k)
                        held_reversals += 1
                elif degrees[a] != degrees[b]:
                    identified, unexposed = (a, b) if degrees[a] else (b, a)
                    q = (identified, unexposed)
                    assert score(matrix, q, q) > score(matrix, q, q[::-1])
                    assert score(matrix, q, q) == score(matrix, q, (identified, identified))
                    q = q[::-1]
                    assert score(matrix, q, q) > score(matrix, q, q[::-1])
                    assert score(matrix, q, q) == score(matrix, q, (identified, identified))
                    missing += 1
    return {"loop_free_graphs_with_regular_exposure_on_seen_symbols": graphs,
            "exact_stationary_coordinate_equations": gradients,
            "strict_familiar_wrong_candidate_checks": candidates,
            "unseen_pair_reversals_with_every_fit_score_unchanged": held_reversals,
            "one_missing_identity_reciprocal_pass_with_full_bank_tie": missing}


if __name__ == "__main__":
    print(json.dumps({"generated_only": True, "fit_performed": False,
                      "exact_cartesian_candidate_probabilities": check_partitions(),
                      "incomplete_bank_product_counterexample": True,
                      **check_regular_graphs()}, sort_keys=True, separators=(",", ":")))
