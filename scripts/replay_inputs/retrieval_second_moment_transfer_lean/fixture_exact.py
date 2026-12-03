"""Independent exact rational checks for fixed-design moment transfer."""

from fractions import Fraction as F
from itertools import product
import json


def transpose(a):
    return tuple(zip(*a, strict=True))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def mul(a, b):
    return tuple(tuple(dot(row, col) for col in transpose(b)) for row in a)


def sub(a, b):
    return tuple(tuple(x - y for x, y in zip(ar, br, strict=True))
                 for ar, br in zip(a, b, strict=True))


def diag(values):
    return tuple(tuple(v if i == j else F(0) for j in range(len(values)))
                 for i, v in enumerate(values))


def trace(a):
    return sum(row[i] for i, row in enumerate(a))


def minus(x):
    return tuple(-v for v in x)


def outer(a, b):
    return tuple(tuple(x * y for y in b) for x in a)


def sum_matrices(a):
    return tuple(tuple(sum(vs) for vs in zip(*rows, strict=True)) for rows in zip(*a, strict=True))


def mean_moment(points):
    return tuple(tuple(v / len(points) for v in row) for row in sum_matrices([outer(x, x) for x in points]))


def value(a, x):
    return dot(x, tuple(dot(row, x) for row in a))


def mean_value(a, points):
    return sum(value(a, x) for x in points) / len(points)


def measured_gap(a, reference, audit):
    return mean_value(a, reference) - mean_value(a, audit)


def exact_geometry():
    positive = (F(3, 5), F(4, 5))
    downward = (F(3, 5), -F(4, 5))
    a = (positive, downward)
    b = (minus(positive), minus(downward))
    assert all(dot(x, x) == 1 for x in a + b)
    assert mean_moment(a) == mean_moment(b)
    # Every bijection has mean distance >= 6/5. Each possible pair already has that lower bound.
    assert all(dot(tuple(u - v for u, v in zip(x, y, strict=True)),
                   tuple(u - v for u, v in zip(x, y, strict=True))) >= F(36, 25) for x, y in product(a, b))
    arbitrary = ((F(2), F(7, 6)), (F(1, 2), F(5)))
    assert measured_gap(arbitrary, a, b) == 0

    a = (positive,)
    b = (downward,)
    shift = sub(mean_moment(a), mean_moment(b))
    assert shift == ((F(0), F(24, 25)), (F(24, 25), F(0)))
    axis_design = diag((F(1), F(0)))
    aligned_design = ((F(1, 2), F(1, 2)), (F(1, 2), F(1, 2)))
    opposite_design = sub(diag((F(1), F(1))), aligned_design)
    assert measured_gap(axis_design, a, b) == trace(mul(axis_design, shift)) == 0
    assert measured_gap(aligned_design, a, b) == trace(mul(aligned_design, shift)) == F(24, 25)
    assert measured_gap(opposite_design, a, b) == -F(24, 25)

    # A fixed finite ridge design pair in the ambient three-dimensional coordinates.
    # The common anchor is e0. Each arm adds one orthogonal unit feature.
    # The residual drop per arm is exactly 1/(1+1/4) in its new feature direction.
    goal = (F(0), F(1), F(0))
    other = (F(0), F(0), F(1))
    rho = F(4, 5)
    arms = (diag((1 - rho, 1 - rho, F(1))), diag((1 - rho, F(1), 1 - rho)))
    difference = sub(arms[1], arms[0])
    delta = sub(mean_moment((goal,)), mean_moment((other,)))
    factors = transpose((goal, other))
    spectrum = (rho, -rho)
    contrast = mul(mul(factors, diag(spectrum)), transpose(factors))
    assert contrast == difference
    on_factor = mul(mul(transpose(factors), delta), factors)
    assert tuple(on_factor[i][i] for i in range(len(spectrum))) == (F(1), F(-1))
    assert measured_gap(difference, (goal,), (other,)) == trace(mul(difference, delta)) == F(8, 5)
    assert sum(lam * on_factor[i][i] for i, lam in enumerate(spectrum)) == F(8, 5)

    a = ((F(1), F(0)),)
    b = ((F(1, 2), F(0)),)
    constant = diag((F(1, 2), F(1, 2)))
    energy_shift = trace(sub(mean_moment(a), mean_moment(b)))
    assert energy_shift == F(3, 4) and measured_gap(constant, a, b) == energy_shift / 2
    return {"identical_unit_moments_with_every_pair_distance_at_least": "6/5",
            "exact_shift_with_identical_moments": "0", "off_diagonal_moment_shift_for_axis_design": "0",
            "sharp_aligned_and_opposite_projection_shifts": ["24/25", "-24/25"],
            "one_column_per_ridge_arm_signed_shift": "8/5", "unequal_feature_energy_keeps_trace_term": "3/8"}


def enumerate_envelope():
    lo, hi = F(-1, 4), F(3, 4)
    middle, radius = (lo + hi) / 2, (hi - lo) / 2
    counts = {"scalar_spectrum_design_rows": 0, "trace_zero_rows": 0, "attainment_per_spectrum": 0}
    for eig in product(map(F, (-2, -1, 0, 1, 2)), repeat=4):
        signed_min = dot(eig, tuple(lo if l >= 0 else hi for l in eig))
        signed_max = dot(eig, tuple(hi if l >= 0 else lo for l in eig))
        energy = sum(eig)
        spread = sum(map(abs, eig))
        observed_min, observed_max = None, None
        for d in product((lo, F(1, 8), hi), repeat=4):
            shifted = dot(eig, d)
            assert signed_min <= shifted <= signed_max
            assert abs(shifted - middle * energy) <= radius * spread
            counts['scalar_spectrum_design_rows'] += 1
            if energy == 0:
                assert abs(shifted) <= radius * spread
                counts['trace_zero_rows'] += 1
            observed_min = shifted if observed_min is None else min(observed_min, shifted)
            observed_max = shifted if observed_max is None else max(observed_max, shifted)
        assert observed_min == signed_min == middle * energy - radius * spread
        assert observed_max == signed_max == middle * energy + radius * spread
        counts['attainment_per_spectrum'] += 1
    return counts


def gram_square_cases():
    columns = ((F(1), F(1, 2)), (F(-1, 3), F(1)), (F(3, 4), F(-2, 3)))
    design = transpose(columns)
    gram = mul(transpose(design), design)
    checked = 0
    for weights in product(map(F, (-1, 0, 2)), repeat=3):
        shift = mul(mul(design, diag(weights)), transpose(design))
        trace_square = trace(mul(shift, shift))
        small_gram = sum(weights[i] * weights[j] * gram[i][j] ** 2 for i,j in product(range(3), repeat=2))
        assert trace_square == small_gram
        determinant = shift[0][0] * shift[1][1] - shift[0][1] ** 2
        nuclear_sq = trace_square + 2 * abs(determinant)
        assert nuclear_sq <= 2 * small_gram
        checked += 1
    return checked


def main():
    print(json.dumps({"exact_rational": True, "native_access": False,
                      "geometric_witnesses": exact_geometry(), "exhaustive": enumerate_envelope(),
                      "signed_small_gram_trace_square_cases": gram_square_cases()}, sort_keys=True))


if __name__ == '__main__':
    main()
