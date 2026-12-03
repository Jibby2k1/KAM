"""Exact rational checks of the degree-weighted ridge perturbation certificate."""

import json
from fractions import Fraction as Q
from math import isqrt
from random import Random


def upper_sqrt(value):
    """Round the square root up to the next 40-bit dyadic if needed."""
    assert value >= 0
    scale = 2**40
    root = Q(isqrt(value.numerator * scale**2 // value.denominator), scale)
    return root if root**2 == value else root + Q(1, scale)


def degree_table(vertex_count, edges):
    degrees = [Q(0)] * vertex_count
    for left, right, weight in edges:
        degrees[left] += weight
        degrees[right] += weight
    return degrees


def objective(edges, x, penalty, signs):
    data_loss = sum(
        weight * (x[left] * x[right] - signs[left] * signs[right])**2
        for left, right, weight in edges
    )
    ridge = sum(coefficient * factor**2 for coefficient, factor in zip(penalty, x))
    return (data_loss + ridge) / 2


def check_case(edges, x, signs, anchor, eps, delta):
    degrees = degree_table(len(x), edges)
    rho = 1 - anchor**2
    assert 0 <= eps < rho < Q(1, 2)
    assert all(weight >= 0 for _, _, weight in edges)
    assert all(abs(change) <= eps * degree for change, degree in zip(delta, degrees))
    gauged = [factor * sign for factor, sign in zip(x, signs)]
    x0 = [anchor * sign for sign in signs]
    stock_penalty = [rho * degree for degree in degrees]
    pert_penalty = [ridge + change for ridge, change in zip(stock_penalty, delta)]
    cost = objective(edges, x, pert_penalty, signs)
    reference = objective(edges, x0, pert_penalty, signs)
    weight_sum = sum(weight for _, _, weight in edges)
    squared_norm = sum(degree * factor**2 for degree, factor in zip(degrees, x))
    assert squared_norm == sum(
        weight * (x[left]**2 + x[right]**2) for left, right, weight in edges
    )
    residual, imbalance, first, second, a_sq = (Q(0) for _ in range(5))
    for left, right, weight in edges:
        u, v = gauged[left], gauged[right]
        prod_err = u * v - anchor**2
        residual += weight * prod_err**2
        imbalance += weight * (u - v)**2
        first += weight * abs(prod_err)
        second += weight * (abs(u) + abs(v)) * abs(u - v)
        a_sq += weight * (abs(u) + abs(v))**2
    stock_min = weight_sum * (rho - rho**2 / 2)
    assert objective(edges, x0, stock_penalty, signs) == stock_min
    gap = objective(edges, x, stock_penalty, signs) - stock_min
    assert gap == (residual + rho * imbalance) / 2 >= 0
    assert first**2 <= weight_sum * residual
    assert second**2 <= a_sq * imbalance <= 2 * squared_norm * imbalance
    vertex_abs = sum(degree * abs(factor**2 - anchor**2)
                     for degree, factor in zip(degrees, x))
    assert vertex_abs <= 2 * first + second
    assert (rho - eps) * squared_norm <= 2 * cost
    if cost > reference:
        return None
    norm_budget = 2 * reference / (rho - eps)
    assert squared_norm <= norm_budget
    assert gap <= eps * vertex_abs / 2
    root_gap_upper = upper_sqrt(gap)
    assert gap <= eps * root_gap_upper * (
        upper_sqrt(2 * weight_sum) + upper_sqrt(squared_norm / rho)
    )
    budget_upper = eps**2 * (
        upper_sqrt(2 * weight_sum) + upper_sqrt(norm_budget / rho)
    )**2
    assert gap <= budget_upper
    min_weight = min(weight for _, _, weight in edges)
    threshold = min_weight * (Q(1, 2) - rho)**2 / 2
    for left, right, _ in edges:
        if gauged[left] * gauged[right] <= Q(1, 2):
            assert threshold <= gap
    return {
        "gap": gap, "budget_upper": budget_upper, "threshold": threshold,
        "weighted_norm": squared_norm, "norm_budget": norm_budget,
        "certified": budget_upper < threshold,
    }


def named_examples():
    # Weighted degrees 1, 13/4, 7/2, 3/4, 0. Vertex 4 is isolated.
    graph = [(0, 2, Q(1)), (1, 2, Q(5, 2)), (1, 3, Q(3, 4))]
    degrees = degree_table(5, graph)
    signs = [1, -1, -1, 1, -1]
    anchor = Q(7, 8)
    eps = Q(1, 512)
    x = [(anchor + Q(1, 4096)) * sign for sign in signs]
    x[-1] = Q(123)  # A free isolate does not affect the comparison.
    test = check_case(graph, x, signs, anchor, eps, [-eps * degree for degree in degrees])
    assert test is not None and test["certified"] and test["gap"] > 0
    zero = check_case(graph, [anchor * sign for sign in signs], signs, anchor, Q(0), [Q(0)] * 5)
    assert zero is not None and zero["certified"] and zero["gap"] == 0

    # When every delta is -eps*d, square completion at rho-eps is exact.
    # Uniform squared factors suffice to check every equality rationally.
    rho, weight_sum = 1 - anchor**2, sum(weight for _, _, weight in graph)
    order_witnesses = {}
    for shrinkage in (Q(1, 16), Q(1, 128), Q(1, 1024)):
        optimum_product = 1 - rho + shrinkage
        cost = lambda product, strength: weight_sum * ((product - 1)**2 / 2 + strength * product)
        gap = cost(optimum_product, rho) - cost(1 - rho, rho)
        assert gap == weight_sum * shrinkage**2 / 2
        assert cost(optimum_product, rho - shrinkage) < cost(1 - rho, rho - shrinkage)
        order_witnesses[str(shrinkage)] = str(gap)
    one_edge_weight, equality_product = Q(3, 4), Q(1, 2)
    one_edge_gap = one_edge_weight * (equality_product - (1 - rho))**2 / 2
    assert one_edge_gap == one_edge_weight * (Q(1, 2) - rho)**2 / 2
    return {
        "degrees": [str(degree) for degree in degrees],
        "exact_half_product_threshold_attained": str(one_edge_gap),
        "irregular_signed_isolated_example": {
            key: str(value) if isinstance(value, Q) else value for key, value in test.items()
        },
        "order_eps_squared_witnesses": order_witnesses,
        "zero_gap_case_admitted": True,
    }


def generated_examples():
    rng = Random(555041)
    counts = {"total": 0, "comparison_holds": 0, "comparison_fails": 0,
              "certified": 0, "accepted_not_certified": 0, "included_zero_weight": 0}
    for index in range(192):
        edges = [
            (i, j, Q(rng.randint(int(index % 3 != 0), 15), rng.randint(1, 9)))
            for i in range(3) for j in range(3, 7) if rng.randrange(3) != 0
        ]
        if not edges:
            edges = [(0, 3, Q(1))]
        anchor = [Q(3, 4), Q(7, 8), Q(15, 16)][index % 3]
        rho = 1 - anchor**2
        eps = rho / [2, 64, 1000, 5000][index % 4]
        degrees = degree_table(8, edges)
        signs = [rng.choice((-1, 1)) for _ in degrees]
        if index % 2:
            delta = [-eps * degree for degree in degrees]
            x = [(anchor + eps / 8) * sign for sign in signs]
        else:
            delta = [eps * degree * Q(rng.randrange(-4, 5), 4) for degree in degrees]
            x = [(anchor + Q(rng.randrange(-8, 9), 128)) * sign for sign in signs]
        result = check_case(edges, x, signs, anchor, eps, delta)
        counts["total"] += 1
        counts["included_zero_weight"] += any(weight == 0 for _, _, weight in edges)
        if result is None:
            counts["comparison_fails"] += 1
        else:
            counts["comparison_holds"] += 1
            counts["certified" if result["certified"] else "accepted_not_certified"] += 1
    assert all(counts.values())
    return counts


if __name__ == "__main__":
    receipt = {"study": "e555-weighted-ridge-perturbation",
               "arithmetic": "exact rational; square-root bounds rounded upward by 2^-40 or less",
               "named": named_examples(), "generated": generated_examples()}
    print(json.dumps(receipt, indent=2, sort_keys=True))
