"""Independent rational and full-size invented E661 verification."""

from argparse import ArgumentParser
from fractions import Fraction as F
from itertools import permutations
import json
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import interval_e620 as iv
import observe_e651 as parent
import resolution_e661 as core


def dot(a, b):
    return sum(F(float(x)) * F(float(y)) for x, y in zip(a, b, strict=True))


def brute_energy(query, banks, chart, inverse):
    """Real bilinear products over every ordered key pair from original coordinates."""
    rank, dimension, width = chart.coefficients.shape
    result = []
    for column in inverse.T:
        coefficients = [[dot(chart.coefficients[i, j], column) for j in range(dimension)]
                        for i in range(rank)]
        energy = F(0)
        for q in query:
            projected_q = [dot(q, chart.left[:, i]) for i in range(rank)]
            for bank in banks:
                values = [
                    sum(projected_q[i] * sum(F(float(k[j])) * coefficients[i][j]
                                             for j in range(dimension))
                        for i in range(rank))
                    for k in bank
                ]
                energy += sum((a - b)**2 for a, b in permutations(values, 2)) / (
                    len(values) * (len(values) - 1)
                )
        result.append(energy / (len(query) * len(banks)))
    assert len(result) == width
    return result


def verify_energy(deadline):
    query = np.array([[1, 2, -1], [-1, 0, 2], [0, 1, 1], [2, -1, 0]], dtype="<f8") / 4
    banks = (
        np.array([[1, 0, 0], [0, 1, 1]], dtype="<f8") / 2,
        np.array([[1, 1, -1], [-1, 2, 1], [-1, 2, 1], [1, 0, 0]], dtype="<f8") / 4,
    )
    left = np.array([[1, 0], [1, 1], [0, -1]], dtype="<f8") / 2
    right = np.array([
        [[1, 1, 0], [0, -1, 2], [0, 0, 1]],
        [[1, 0, 0], [1, 1, 0], [-1, 1, -1]],
    ], dtype="<f8") / 4
    chart = parent.Chart(left, right, {})
    transformed = np.array([[2, 0, 1], [0, 1, -1], [-1, 1, 0]], dtype="<f8") / 2
    raw_bank = np.concatenate(banks)
    offsets = np.array([0, 2, 6], dtype=np.int64)
    projected = parent.ExactChart(query, raw_bank, chart, deadline)
    ranges = core.product_column_energies(projected, offsets, transformed, deadline)
    expected = brute_energy(query, banks, chart, transformed)
    assert all(F(float(lo)) <= value <= F(float(hi))
               for lo, hi, value in zip(*ranges, expected, strict=True))
    assert all(value > 0 for value in expected)
    return {"rational_column_energies": [str(x) for x in expected],
            "unequal_bank_uniform_weights_verified": True,
            "duplicate_occurrences_count_as_distinct_indices": True,
            "explicit_ordered_bank_pairs_per_query": 14}


def verify_diagonal():
    # E(B_j)=||B_j||² in this diagonal reference example.
    diagonal = np.diag([2.**-14, 0.5, 1.0]).astype("<f8")
    inverse, transformed, residual = core.inverse_product(diagonal, iv.point(diagonal))
    energies = iv.point(np.array([2.**28, 4., 1.], dtype="<f8"))
    result = core.certify_resolution(transformed, residual, energies)
    assert np.array_equal(inverse, np.diag([2.**14, 2., 1.]))
    assert result["product_amplification"]["lower"] <= 2.**14
    assert result["product_amplification"]["upper"] >= 2.**14
    alpha_score = F(result["witness_selected_max_absolute_upper"])
    min_witness = F(result["witness_product_norm"]["lower"])
    for bits, row in result["grid"].items():
        step_half = F(1, 2**(int(bits)+1))
        assert row["witness_maps_both_worlds_to_zero_certified"] == (alpha_score < step_half)
        assert F(row["worst_case_product_error_upper"])**2 >= 3 * F(2**14)**2 * step_half**2
    assert F(999, 1000) * F(core.RHO) <= min_witness <= F(core.RHO)
    half = 2.**-21
    strict = core.quantization_grid(2.**14, float(np.nextafter(half, 0.0)), 3, core.RHO)
    exact_tie = core.quantization_grid(2.**14, half, 3, core.RHO)
    assert strict["20"]["witness_maps_both_worlds_to_zero_certified"]
    assert not exact_tie["20"]["witness_maps_both_worlds_to_zero_certified"]
    # RT orientation matters. A noncommuting wrong inverse here gives residual >=1
    # only under the ordered product T B used by the theorem.
    unequal = np.diag([2.**12, 2.**-12]).astype("<f8")
    bad = np.diag([2.**-12, 2.**12]).astype("<f8")
    bad[0, 1] = 2.**-4
    assert np.linalg.norm(np.eye(2) - bad @ unequal) < 1
    assert np.linalg.norm(np.eye(2) - unequal @ bad) > 1
    try:
        core.inverse_product(unequal, iv.point(unequal), proposal=bad)
    except core.Stop as error:
        assert str(error) == "e661-right-inverse-residual-not-below-one"
    else:
        raise AssertionError("incorrect orientation or accepted inverse")
    assert [row["resolution_decision"] for row in result["grid"].values()] == [
        "ambiguity-certified", "ambiguity-certified", "unresolved", "unresolved",
        "recovery-certified", "recovery-certified", "recovery-certified",
    ]
    return {"diagonal_analytic_amplification": 2**14,
            "fixed_grid_decisions": {bits: info["resolution_decision"]
                                     for bits, info in result["grid"].items()},
            "exact_midpoint_quantizer_tie_not_certified": True,
            "left_good_right_bad_inverse_rejected": True}


def verify_full(deadline):
    sizes = (57,) * 42 + (56,) * 147 + (26,) * 18 + (25,) * 28
    rng = np.random.Generator(np.random.PCG64(661079))
    query = (rng.standard_normal((470, 384)) * 0.05).astype("<f4").astype("<f8")
    banks = tuple((rng.standard_normal((m, 384)) * 0.05).astype("<f4").astype("<f8")
                  for m in sizes)
    for bank in banks[::19]:
        bank[1] = bank[0]
    expected = parent.investigate(query, banks, deadline)
    result = core.investigate(query, banks, deadline, expected_e651=expected)
    assert result["source_banks"] == 235 and result["source_query_occurrences"] == 470
    assert result["source_candidate_occurrences"] == 11794
    assert result["complete_cross_observations"] == 23118
    assert result["fixed_e651_pivot_observations"] == 60
    assert result["e651_safe_selection_census_exact"]
    assert result["positive_amplification_lower_bound_columns"] == 60
    assert 0 < result["product_amplification"]["lower"] <= result["product_amplification"]["upper"]
    assert result["inverse_residual_frobenius_upper"] < 1
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    deadline = monotonic() + 900
    with threadpool_limits(limits=2):
        pools = threadpool_info()
        assert pools and all(0 < row["num_threads"] <= 2 for row in pools)
        summary = {
            "generated_only": True,
            "exact_product": verify_energy(deadline),
            "analytic_resolution": verify_diagonal(),
        }
        if args.full:
            summary["full_invented"] = verify_full(deadline)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
