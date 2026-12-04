"""Verify interaction geometry with invented weights and no saved checkpoints."""

import numpy as np
import torch

from audit_gain_geometry import (
    AGES, H, ORDERS, PRIMARY, W, cue_coordinates, final_intervals, finite_surface, hessian_metrics,
    origin_hessian, paired_differences, probe, quadrature, summarize_cell,
)


def check_invariance(hermite):
    rng = np.random.default_rng(912183)
    inward = rng.normal(0., .25, size=(H, W))
    outward = rng.normal(size=H)
    basis, _ = np.linalg.qr(rng.normal(size=(W, W)))
    physical_rotation, _ = np.linalg.qr(rng.normal(size=(W, W)))
    nuisance_rotation, _ = np.linalg.qr(rng.normal(size=(W - 2, W - 2)))
    transform = np.eye(W)
    transform[2:, 2:] = nuisance_rotation
    order = rng.permutation(H)
    canonical = cue_coordinates(inward, basis)
    rotated = cue_coordinates(inward @ physical_rotation, basis @ physical_rotation)
    np.testing.assert_allclose(rotated, canonical, atol=2e-15, rtol=0.)
    nuisance = cue_coordinates(inward, transform @ basis)
    hessian = origin_hessian(canonical, outward, 2.)
    variants = ((canonical[order], outward[order], np.eye(W)), (nuisance, outward, transform))
    reference_surface = finite_surface(canonical, outward, "silu", 2., hermite[64])
    for weights, coefficients, coordinate_change in variants:
        alternate_hessian = origin_hessian(weights, coefficients, 2.)
        np.testing.assert_allclose(alternate_hessian, coordinate_change @ hessian @ coordinate_change.T,
                                   atol=2e-15, rtol=0.)
        np.testing.assert_allclose(finite_surface(weights, coefficients, "silu", 2., hermite[64]),
                                   reference_surface, atol=5e-15, rtol=0.)
        np.testing.assert_allclose(list(hessian_metrics(alternate_hessian).values()),
                                   list(hessian_metrics(hessian).values()), atol=2e-15, rtol=0.)

    params = torch.from_numpy(canonical)
    output = torch.from_numpy(outward)

    def independently_differentiate(coordinates):
        preactivation = params @ coordinates
        return ((preactivation + 2. * preactivation * torch.tanh(preactivation / 2)) * output).sum()

    direct = torch.autograd.functional.hessian(independently_differentiate, torch.zeros(W, dtype=torch.float64))
    np.testing.assert_allclose(direct.numpy(), hessian, atol=2e-15, rtol=0.)

    quadratic = finite_surface(canonical, outward, "quadratic", .5, hermite[64])
    coefficient = origin_hessian(canonical, outward, .5)[0, 1]
    np.testing.assert_allclose(quadratic, coefficient, atol=5e-15, rtol=0.)


def check_controls(hermite):
    inward = np.zeros((H, W))
    inward[:2, :2] = ((1., 1.), (1., -1.))
    outward = np.zeros(H)
    outward[:2] = (.5, -.5)
    correct, surfaces, status = probe(inward, outward, "quadratic", 1., hermite)
    assert status == "positive" and correct["installed_product_coefficient"] == 1.
    assert abs(correct["signed_product_alignment"] - 1.) < 1e-15
    assert correct["off_factor_frobenius_fraction"] == 0.
    np.testing.assert_allclose(surfaces["raw"], 1., atol=1e-15, rtol=0.)

    opposite = probe(inward, -outward, "quadratic", 1., hermite)
    assert opposite[2] == "negative" and opposite[1]["normalized"] is None
    assert abs(opposite[0]["signed_product_alignment"] + 1.) < 1e-15
    zero = probe(inward, np.zeros(H), "silu", 2., hermite)
    assert zero[2] == "zero" and zero[1]["normalized"] is None
    assert zero[0]["signed_product_alignment"] is None
    assert zero[0]["off_factor_frobenius_fraction"] is None
    np.testing.assert_array_equal(zero[1]["raw"], 0.)
    return (correct, surfaces, status), opposite, zero


def check_reduction(rows, hermite):
    correct, opposite, zero = rows
    only_one = summarize_cell((1, 2, 3), (correct, opposite, zero))
    assert only_one["normalization_counts"] == {"positive": 1, "zero": 1, "negative": 1}
    assert only_one["by_seed"]["1"]["normalized_loo_distance"] is None
    assert only_one["by_seed"]["1"]["normalized_mean_pairwise_rms"] is None
    assert only_one["by_seed"]["2"]["normalized_mean"] is None
    assert only_one["scalar_summary"]["raw_loo_distance"]["defined_seeds"] == 3
    np.testing.assert_allclose(only_one["by_seed"]["3"]["raw_loo_distance"], 0., atol=1e-15, rtol=0.)
    np.testing.assert_allclose(only_one["by_seed"]["3"]["raw_mean_pairwise_rms"], 1., atol=1e-15, rtol=0.)

    inward = np.zeros((H, W))
    inward[:2, :2] = ((1., 1.), (1., -1.))
    outward = np.zeros(H)
    outward[:2] = (.5, -.5)
    amplified = probe(inward, outward, "quadratic", 2., hermite)
    before = summarize_cell((1, 2, 3), (correct, correct, zero))
    after = summarize_cell((1, 2, 3), (amplified, correct, opposite))
    np.testing.assert_allclose(after["by_seed"]["1"]["normalized_loo_distance"], 0., atol=1e-15, rtol=0.)
    assert abs(after["by_seed"]["1"]["raw_loo_distance"] - 2.) < 1e-15
    paired = paired_differences(after, before, (1, 2, 3))
    assert paired["by_seed"]["1"]["installed_product_coefficient"] == 1.
    results = final_intervals({"fixture": {str(AGES[-1]): paired}}, draws=100)["fixture"]
    for metric in PRIMARY:
        assert results[metric]["paired_seeds"] == 2
        np.testing.assert_allclose(results[metric]["percentile_95"], [0., 0.], atol=1e-15, rtol=0.)


def main():
    torch.set_num_threads(1)
    hermite = {n: quadrature(n) for n in ORDERS}
    check_invariance(hermite)
    check_reduction(check_controls(hermite), hermite)
    print("Generated geometry checks passed for function invariance, quadratic identity, and paired reduction")


if __name__ == "__main__":
    main()
