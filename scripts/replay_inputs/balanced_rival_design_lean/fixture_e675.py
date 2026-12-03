"""Independent exact enumeration and two-query score witnesses for E675."""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
import json


def enumerate_designs():
    totals = Counter()
    levels = (F(-3, 2), F(0), F(1, 7))
    for n in (2, 4, 6):
        ids = frozenset(range(n))
        schedules = tuple(map(frozenset, combinations(ids, n // 2)))
        for z in product(levels, repeat=n):
            signed = {
                chosen: sum((z[i] if i in chosen else -z[i]) for i in ids)
                for chosen in schedules
            }
            ceiling = max(signed.values())
            optimal = {chosen for chosen in schedules if signed[chosen] == ceiling}
            selected = frozenset(sorted(ids, key=lambda i: (-z[i], i))[:n // 2])
            assert selected in optimal
            assert (ceiling == 0) == (len(set(z)) == 1)
            assert (ceiling > 0) == (len(set(z)) > 1)
            assert (len(optimal) == 1) == (
                min(z[i] for i in selected) > max(z[i] for i in ids - selected)
            )
            for chosen, value in signed.items():
                assert value == -signed[ids - chosen]
                assert (chosen in optimal) == all(
                    z[i] <= z[j] for i in ids - chosen for j in chosen
                )
                assert (chosen in optimal) == all(
                    z[i] == z[j] for i in chosen - selected for j in selected - chosen
                )
                totals["schedule_scores"] += 1
            totals["finite_score_rosters"] += 1
            totals["multiple_maximum_rosters"] += len(optimal) > 1
            totals["constant_rosters"] += len(set(z)) == 1
    return dict(totals)


def add(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def scale(k, x):
    return tuple(k * v for v in x)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def total(xs):
    result = (F(0), F(0))
    for x in xs:
        result = add(result, x)
    return result


def draw_gadget(z):
    # Golds at opposite corners. Each view uses the same two physical negatives.
    cells = ((F(3), F(1)), (F(1), F(1) - z),
             (F(1), F(1) + z), (F(4), F(1)))
    questions = ((F(1), F(1)), (F(1), F(-1)))
    row = ((0, 0, 1), (1, 3, 2))
    col = ((0, 0, 2), (1, 3, 1))
    for slot in range(3):
        assert Counter(r[slot] for r in row) == Counter(c[slot] for c in col)
    assert row != col

    def initial_descent(edges):
        # At zero base margins, each unit-weight logistic edge supplies half its feature.
        return total(tuple(scale(F(1, 2), tuple(
            q * d for q, d in zip(questions[question], sub(cells[gold], cells[neg]), strict=True)
        )) for question, gold, neg in edges))

    return initial_descent(row), initial_descent(col)


def covary(x, y):
    return (x + y, x + 2*y)


def solve_covar(p, q):
    x, y = 2*p - q, q - p
    assert covary(x, y) == (p, q)
    return x, y


def paired_witness():
    z = tuple(map(F, (-2, -1, 1, 2)))
    edges = tuple(map(draw_gadget, z))
    center = total(scale(F(1, 2), add(row, col)) for row, col in edges)
    signed = [scale(F(1, 2), sub(row, col)) for row, col in edges]
    assert center == (10, 0)
    assert signed == [(F(0), v) for v in z]
    a = (F(0), F(1))
    assert dot(a, center) == 0
    first = total(edge[0 if i >= 2 else 1] for i, edge in enumerate(edges))
    other = total(edge[1 if i >= 2 else 0] for i, edge in enumerate(edges))
    assert (first, other) == ((F(10), F(6)), (F(10), F(-6)))
    assert dot(a, sub(first, other)) == 12

    # Equal test margins on an orthogonal direction and reversed on the opposite direction.
    blind = (F(1), F(0))
    opposite = (F(0), F(-1))
    assert dot(blind, first) == dot(blind, other) == 10
    assert dot(opposite, first) == -6 and dot(opposite, other) == 6

    # A common strictly convex quadratic can reverse projected ranking after fitting.
    # Its Hessian quadratic form is (x+y)^2+y^2. Both objectives start at the origin.
    curved_first = (F(18), F(6))
    curved_other = (F(2), F(-6))
    assert scale(F(1, 2), add(curved_first, curved_other)) == center
    assert dot(a, sub(curved_first, curved_other)) == 12
    endpoint_first, endpoint_other = (solve_covar(*d) for d in (curved_first, curved_other))
    endpoint_margin = dot(a, sub(endpoint_first, endpoint_other))
    assert endpoint_margin == -4

    # Post-selecting the sign from the evaluated comparison guarantees an apparent
    # advantage on it, even when a whole independent pair has zero expected gain.
    fresh_contrasts = []
    for seen_sign, fresh_sign in product((-1, 1), repeat=2):
        chosen_order = seen_sign
        assert seen_sign * chosen_order * 12 == 12
        fresh_contrasts.append(fresh_sign * chosen_order * 12)
    assert sum(fresh_contrasts) == 0
    return {
        "actual_two_query_gadgets": len(edges),
        "matched_query_gold_negative_marginals": True,
        "common_gradient": [str(x) for x in center],
        "balanced_projected_gradient_pair": [str(dot(a, first)), str(dot(a, other))],
        "orthogonal_held_unchanged": str(dot(blind, first)),
        "wrong_sign_held_pair": [str(dot(opposite, first)), str(dot(opposite, other))],
        "quadratic_fixed_curvature_initial_projected_contrast": "12",
        "quadratic_fixed_curvature_fitted_projected_contrast": str(endpoint_margin),
        "postselected_apparent_contrast": "12",
        "independent_contrast_expectation": str(F(sum(fresh_contrasts), len(fresh_contrasts))),
    }


if __name__ == "__main__":
    print(json.dumps({
        "study": "e675-balanced-rival-generated-checks",
        "selector": enumerate_designs(),
        "witness": paired_witness(),
    }, indent=2, sort_keys=True))
