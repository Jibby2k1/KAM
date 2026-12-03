"""Generated exact rational fixtures for transported deficits and matched marginal laws."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from math import isqrt


def mean(values):
    materialized = tuple(values)
    return sum(materialized, Q(0)) / len(materialized)


def average_score(score, states):
    return mean(score(state) for state in states)


def marginals(states):
    return [Counter(state[axis] for state in states) for axis in range(len(states[0]))]


def anchor_draws(base, state):
    dimension = len(base)
    hybrids = [base[:i] + (state[i],) + base[i + 1:] for i in range(dimension)]
    return hybrids, [state] + [base] * (dimension - 1)


def sqrt_exact(x):
    candidate = Q(isqrt(x.numerator), isqrt(x.denominator))
    assert candidate**2 == x
    return candidate


def deficit(left, right, suffix):
    return suffix(mean([left, right])) - mean([suffix(left), suffix(right)])


def main():
    add = lambda x: 7 + 3 * x[0] - x[1] ** 2 + 5 * x[2]
    x_y = lambda x: x[0] * x[1]
    x_z = lambda x: x[0] * x[2]
    base = (0, 0, 0)
    checks = 0
    witnesses = 0
    for state in product(range(3), repeat=3):
        hybrids, anchor = anchor_draws(base, state)
        assert marginals(hybrids) == marginals(anchor)
        assert average_score(add, hybrids) == average_score(add, anchor)
        expected = Q(state[0] * state[1], 3)
        assert average_score(x_y, anchor) - average_score(x_y, hybrids) == expected
        checks += 1
        witnesses += expected != 0
    coupled = [(x, y, x) for x, y in product((0, 1), repeat=2)]
    reflected = [(x, y, 1 - x) for x, y in product((0, 1), repeat=2)]
    assert marginals(coupled) == marginals(reflected)
    assert average_score(x_y, coupled) == average_score(x_y, reflected) == Q(1, 4)
    assert average_score(x_z, coupled) - average_score(x_z, reflected) == Q(1, 2)
    assert average_score(add, coupled) == average_score(add, reflected)
    for u,v in [(-Q(1),Q(2)), (Q(1,2),Q(1,2)), (Q(13,31),Q(-8,3))]:
        centered = lambda x: (x[0]-u)*(x[2]-v)
        assert average_score(centered, coupled) - average_score(centered, reflected) == Q(1,2)

    initial = (Q(1), Q(7))
    intermediate = tuple(x*x for x in initial)
    final = tuple(sqrt_exact(x) for x in intermediate)
    first = deficit(*initial, lambda x: sqrt_exact(x*x))
    middle = deficit(*intermediate, sqrt_exact)
    last = deficit(*final, lambda x: x)
    assert [first, middle, last] == [0, 1, 0]
    transported = [first-middle, middle-last]
    assert transported == [-1, 1] and sum(transported) == first-last
    segment = lambda t: (t, t*t)
    readout = lambda x: x[0]
    endpoint_mid = tuple(mean([a,b]) for a,b in zip(segment(Q(0)),segment(Q(2)),strict=True))
    issued_from_mid = segment(Q(1))
    assert [a-b for a,b in zip(issued_from_mid,endpoint_mid,strict=True)] == [0,-1]
    assert readout(issued_from_mid) - readout(endpoint_mid) == 0
    print(json.dumps({
        "generated_only": True,
        "three_coordinate_anchor_cases": checks,
        "anchor_nonadditivity_witnesses": witnesses,
        "selected_coupling_difference_for_visible_product": "1/2",
        "selected_coupling_difference_for_other_nonadditive_product": "0",
        "exact_signed_segment_cancellation": list(map(str, transported)),
        "unseen_hidden_defect": ["0", "-1"],
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
