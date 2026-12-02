"""Check signed-margin certificates with independent Euclidean arithmetic."""
from fractions import Fraction as F
from itertools import product
import json
from random import Random


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def add(v, w):
    return tuple(a + b for a, b in zip(v, w))


def scale(s, v):
    return tuple(s * a for a in v)


def lifted(points, weights, residual):
    return tuple(sum(x[j] * a for x, a in zip(points, weights)) + residual[j]
                 for j in range(len(residual)))


def certificate_holds(held, guaranteed, budget_squared, residual_squared):
    # Check held >= guaranteed - sqrt(budget_squared * residual_squared) without floats.
    shortfall = guaranteed - held
    return shortfall <= 0 or shortfall**2 <= budget_squared * residual_squared


def bounded_cases():
    rng = Random(904013)
    possible = tuple(product(range(-1, 2), repeat=3))
    for _ in range(1024):
        w, r = rng.choice(possible), rng.choice(possible)
        xyz = tuple(rng.choice(possible) for _ in range(4))
        weights = tuple(F(rng.randint(0, 5), rng.randint(1, 7)) for _ in xyz)
        actual = tuple(dot(w, x) for x in xyz)
        delta = tuple(F(rng.randint(0, 6), 10) for _ in xyz)
        error = tuple(rng.randint(-1, 1)*eps for eps in delta)
        observed = tuple(m + e for m, e in zip(actual, error))
        lower = tuple(m - eps for m, eps in zip(observed, delta))
        z = lifted(xyz, weights, r)
        bound_sq = dot(w, w) + F(rng.randint(0, 7), 10)
        guaranteed = dot(weights, lower)
        held = dot(w, z)
        assert all(abs(est - m) <= eps for est, m, eps in zip(observed, actual, delta))
        assert certificate_holds(held, guaranteed, bound_sq, dot(r, r))
        # Whenever the exact arithmetic certificate has positive surplus, so does the held margin.
        if guaranteed > 0 and guaranteed**2 > bound_sq * dot(r, r):
            assert held > 0
        yield guaranteed, held


def main():
    limits = tuple(bounded_cases())
    w, x, B = (3, 4), (1, 1), 5
    assert dot(w, w) == B**2 and dot(w, x) == 7
    observed_margin, error_bound = F(29, 4), F(1, 4)
    assert observed_margin - error_bound == 7
    equalities = near_ties = 0
    for multiple in (F(1, 1000), F(1, 20), F(1), F(139, 100), F(7, 5), F(3, 2)):
        r = scale(-multiple/B, w)
        z = add(x, r)
        assert dot(r,r) == multiple**2
        assert dot(w,z) == observed_margin - error_bound - B * multiple
        equalities += 1
        near_ties += dot(w, z) == 0
        assert z[0] != z[1]
    adverse_w = (-3, 4)
    assert dot(adverse_w, adverse_w) == B**2
    assert dot(adverse_w, x) == 1
    assert dot(adverse_w, (F(2, 5), F(1, 5))) == F(-2, 5)
    for requested in (F(-10**12), F(-11, 13), F(0), F(10**12)):
        unknown = (1, requested - 1)
        assert dot(unknown, (1, 0)) == 1
        assert dot(unknown, (1, 1)) == requested
    print(json.dumps({
        "exact_rational_bound_cases": len(limits),
        "nonzero_residual_equality_cases": equalities,
        "zero_surplus_tie_cases": near_ties,
        "same_norm_sign_only_reversal": True,
        "prescribed_unbounded_margin_cases": 4,
        "sharp_training_lower_margin": 7,
        "sharp_held_margin_at_unit_residual": 2,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
