"""Generated-only verification of all-head capture and mechanism discriminators."""

from dataclasses import replace
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from audit_e701 import AuditStop, audit_row, audit_rows, capture_all, same_bits
from project_e697 import ProjectionError, fit_fixed_keys


def run_row(keys, values, m, query, ov=None):
    if ov is None:
        ov = np.eye(values.shape[1])
    score = keys @ (query * m) - (keys**2) @ m / 2
    probability = np.exp(score - score.max())
    probability /= probability.sum()
    stock = probability @ values
    return audit_row(keys, keys, query, score, probability, values, m, 1.0, stock, ov, fit_fixed_keys)


def generated_geometry():
    K = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    q = np.array([0., 1.])
    M = np.array([2., 1.])
    h = -(K*K) @ M / 2
    active = run_row(K, h[:, None], M, q)
    assert active["h_weighted_rms"] > .1 and active["h_residual_raw_share"] > .25
    assert active["fixed_key_forward_kl"] > .001 and active["finite_pre_ov_rms"] > .01
    assert active["value_orthogonal_rms"] > .1
    assert abs(active["finite_post_ov_rms"] - active["finite_pre_ov_rms"]) < 1e-15
    isotropic = run_row(K, h[:, None], np.ones(2), q)
    assert isotropic["h_weighted_rms"] == 0 and isotropic["h_residual_raw_share"] is None
    assert isotropic["tangent_normalized_coupling"] is None and isotropic["fixed_key_forward_kl"] < 1e-26

    absorbable = run_row(K[[0, 2, 3]], np.array([[0.], [1.], [4.]]), M, q)
    assert absorbable["h_weighted_rms"] > .1 and absorbable["h_residual_weighted_rms"] < 1e-14
    assert absorbable["fixed_key_forward_kl"] < 1e-25

    affine = run_row(K, K, M, q)
    assert affine["h_residual_weighted_rms"] > .1 and affine["fixed_key_forward_kl"] > .001
    assert affine["value_orthogonal_rms"] < 1e-14
    assert affine["tangent_normalized_coupling"] < 1e-14 and affine["finite_pre_ov_rms"] < 1e-12

    duplicate_keys = np.repeat(K, 2, axis=0)
    opposing_values = np.tile(np.array([[1.], [-1.]]), (4, 1))
    cancellation = run_row(duplicate_keys, opposing_values, M, q)
    assert cancellation["fixed_key_forward_kl"] > .001
    assert abs(cancellation["value_orthogonal_rms"] - 1) < 1e-14
    assert cancellation["tangent_normalized_coupling"] < 1e-14
    assert cancellation["finite_pre_ov_rms"] < 1e-14

    null_map = run_row(K, h[:, None], M, q, np.zeros((2, 1)))
    assert null_map["finite_pre_ov_rms"] == active["finite_pre_ov_rms"]
    assert null_map["finite_post_ov_rms"] == 0 and null_map["finite_post_over_native_rms"] is None

    # Independent scalar weighted normal equations, not the weighted SVD route.
    score = K @ (q*M) + h
    p = np.exp(score - score.max()); p /= p.sum()
    centered_k = K - p @ K
    centered_h = h - p @ h
    coefficient = np.linalg.solve(centered_k.T @ (p[:, None]*centered_k), centered_k.T @ (p*centered_h))
    exact_w = centered_h - centered_k @ coefficient
    v = math.sqrt(float(p @ exact_w**2))
    assert abs(active["h_residual_weighted_rms"] - v) < 1e-14
    return {"unit_sphere_weak_energy": True, "affine_absorbability": True,
            "affine_values_cancel_read": True, "nonaffine_orthogonal_values_cancel_read": True,
            "post_ov_null_map": True, "independent_weighted_normal_equations": True}


def expect_stop(f, reason):
    try:
        f()
    except AuditStop as error:
        assert reason in str(error)
    else:
        raise AssertionError("missing closed gate")


def full_shape(repository):
    sys.path[:0] = [str(repository), str(repository / "scripts")]
    import run_kam_bitemporal_decoder as decoder
    from run_kam_bitemporal_noise import generate
    from run_kam_typed_clock_guard import guarded_tokens

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    scene = generate(701331, 16, 128, "mixed", "cpu")
    permutation = decoder.record_order(16, 128, 701477, "cpu")
    raw, _, _ = decoder.encode(scene, permutation, hide_query_clock=True)
    tokens, positions = guarded_tokens(raw, ranked=True)
    model = decoder.make_decoder("radial_without_position", 701619, "cpu").eval()
    with torch.no_grad():
        for layer, block in enumerate(model.blocks):
            for head in range(4):
                block.context.score.raw_metric[head].copy_(
                    torch.linspace(-0.75, 1.125, 16).roll(layer + head))
    capture = capture_all(model, tokens.contiguous(), positions)
    assert len(capture.blocks) == 2 and capture.stock_capture_exact and capture.pristine_removal_exact
    assert capture.contraction_exact and torch.unique(positions).numel() > 1
    reference = audit_rows(capture, fit_fixed_keys)
    assert len(reference) == 8 and all(len(head) == 16 for head in reference)
    assert all(row["status"] == "complete" for head in reference for row in head)
    assert all(row["visible_keys"] == int(positions[i])+1 for head in reference for i, row in enumerate(head))
    assert all(row["prepared_key_max_unit_norm_error"] < 1e-6 for head in reference for row in head)

    # Values masked at the inspected query cannot affect any audit metric.
    amended = []
    for block in capture.blocks:
        mask = ~capture.allowed[:, None, :, None].expand_as(block.values)
        values = torch.where(mask, 1234., block.values)
        assert same_bits(values[~mask], block.values[~mask])
        amended.append(replace(block, values=values))
    assert audit_rows(replace(capture, blocks=tuple(amended)), fit_fixed_keys) == reference
    broken = capture.allowed.clone()
    broken[0, 0] = False
    expect_stop(lambda: audit_rows(replace(capture, allowed=broken), fit_fixed_keys), "explicit-per-row-causal")

    def no_fit(*_):
        raise ProjectionError("fixture")
    unresolved = audit_rows(capture, no_fit)
    assert all(row["status"] == "unresolved" and row["reason"] == "fixed-key-solver-certificate"
               for head in unresolved for row in head)
    expect_stop(lambda: capture_all(model, tokens[:8], positions[:8]), "b16")
    return {"heads": 8, "audit_rows": 128, "sequence_width": 257, "exact_native_contraction_bits": True,
            "stock_and_pristine_bit_replay": True, "masked_values_cannot_affect_audit": True,
            "wrong_mask_rejected": True, "all_failed_rows_retained_with_safe_status": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({"scope": "generated-only", "geometry": generated_geometry(),
                      "actual_archived_code_shape": full_shape(args.repository)},
                     sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
