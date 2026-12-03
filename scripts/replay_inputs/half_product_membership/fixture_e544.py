"""Generated threshold-boundary, chart equivalence and saved-grid tests."""

from fractions import Fraction as Q
import json
from types import SimpleNamespace

import numpy as np

import diagnose_e544 as work


def objective_separate(state, edges, labels):
    target = Q(0)
    for (i, j), label in zip(edges, labels, strict=True):
        one, two = (float(state[k, index]).as_integer_ratio() for k, index in ((0, i), (1, j)))
        target += (Q(*one) * Q(*two) - int(label)) ** 2
    return float(target / (2 * len(edges)) + sum(Q(*float(x).as_integer_ratio()) ** 2 for x in state.ravel()) /
                 (256 * state.shape[1]))


def test():
    edges = [(i, j) for i in range(4) for j in range(4) if i // 2 == j // 2]
    labels = [1] * len(edges)
    chart = SimpleNamespace(signs=np.ones((2, 4), dtype=np.int8), component=np.array([[0, 0, 1, 1], [0, 0, 1, 1]]))

    def scan(state):
        return work.evaluate_state(state, objective_separate(state, edges, labels), edges, labels, chart)

    boundary = np.ones((2, 4), dtype=np.float64)
    boundary[0, :] = .5
    exact = scan(boundary)
    assert exact.exact_minimum_product == Q(1, 2) and exact.exact_boundary and exact.half_product
    before = boundary.copy()
    before[0, 0] = np.nextafter(.5, 0.)
    lower = scan(before)
    assert lower.exact_minimum_product < Q(1, 2) and lower.all_raw_signs and not lower.half_product
    after = boundary.copy()
    after[0, :] = np.nextafter(.5, 1.)
    assert scan(after).half_product and not scan(after).exact_boundary
    reversal = boundary.copy()
    reversal[:, 2:] *= -1
    eq = scan(reversal)
    assert eq.half_product and eq.gauge == "coherent_some_components_reversed"
    assert scan(-boundary).gauge == "coherent_all_components_reversed"
    bad = boundary.copy()
    bad[0, 0] *= -1
    assert scan(bad).gauge == "mixed_signs_within_component" and not scan(bad).all_raw_signs
    bad[0, 0] = -0.
    zero = scan(bad)
    assert zero.gauge == "contains_zero_factor" and zero.tied_edges == 2 and not zero.half_product
    optimum = np.full((2, 4), np.sqrt(127/128), dtype=np.float64)
    _, near = scan(boundary), scan(optimum)
    assert not exact.exact_near and near.exact_near and near.half_product
    assert work.first_status((False, True, False, True, True)) == ("50", True, True)
    assert work.first_status((False,) * 5) == ("never", False, False)
    assert work.first_status((True,) * 5) == ("0", False, False)
    return {"exact_half_boundary_included": True, "one_ulp_below_excluded_despite_strict_sign": True,
            "exact_zero_and_relative_component_gauges": True, "independent_exact_objective": True,
            "synthetic_saved_exit_and_reentry_detected": True, "generated_only": True, "passed": True}


if __name__ == "__main__":
    print(json.dumps(test(), sort_keys=True, indent=2))
