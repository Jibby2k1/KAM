"""Capture the actual frozen E163 route and its support-coordinate update."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "decoder_prequential_e163"
sys.path.insert(0, str(ORIGINAL))
import experiment as old

PLAN = json.loads((ROOT / "design.json").read_bytes())


def capture(net, ids):
    captured = []

    def record_route(_, __, output):
        captured.append((output.indices.detach().cpu().numpy(), output.weights.detach().cpu().numpy()))

    memory = net.memory_layers[-1]
    handle = memory.router.register_forward_hook(record_route)
    try:
        native = old.one_forward(net, ids)
    finally:
        handle.remove()
    old.require(len(captured) == 1, "final route hook count differs")
    inds, weights = captured[0]
    old.require(inds.shape == weights.shape == (ids.size, 4), "top-four weights shape differs")
    old.require(np.all(np.sort(inds, axis=1)[:, 1:] != np.sort(inds, axis=1)[:, :-1]),
                "duplicate selected support")
    a = np.zeros((ids.size, 32), dtype=np.float64)
    np.put_along_axis(a, inds, weights.astype(np.float64), axis=1)
    return {**native, "weights": a.reshape((*ids.shape, 32))}


def value_matrix(net, projection):
    memory = net.memory_layers[-1]
    old.require(memory.config.num_supports == 32 and memory.config.expert_mode == "vector",
                "registered memory layout differs")
    v = memory.experts.values.detach().cpu().numpy().astype(np.float64)
    g = memory.global_value.detach().cpu().numpy().astype(np.float64)
    scale = float(memory.gate.scale.detach())
    M = (scale * (v + g)) @ projection
    values = np.linalg.svd(M, compute_uv=False)
    rank = int(np.linalg.matrix_rank(M))
    condition = float(values[0] / values[-1])
    old.require(M.shape == (32, 32) and rank == 32 and condition < PLAN["condition_limit"],
                "actual 32D value map failed full-rank/conditioning gate")
    return M, {"rank": rank, "condition_number": condition, "min_singular_value": float(values[-1]),
               "max_singular_value": float(values[0]), "frozen_gate": scale}


def encode(net, panel, projection):
    source = np.column_stack((np.full(len(panel.states), old.TASK_MARKER), panel.states[:, :-1]))
    blocks = [capture(net, source[i:i + old.SETUP["batch_size"]])
              for i in range(0, len(source), old.SETUP["batch_size"])]
    by = {key: np.concatenate([part[key][:, 1:] for part in blocks]) for key in blocks[0]}
    a = by["weights"]
    native_projected = by["route"].astype(np.float64) @ projection
    norm = np.linalg.norm(native_projected, axis=-1, keepdims=True)
    s = np.maximum(norm, old.SETUP["normalization_floor"])
    baseline = native_projected / s
    dense, _ = old.norm_project(by["dense"], projection)
    simplex = float(np.max(np.abs(a.sum(axis=-1) - 1.0)))
    old.require(simplex <= PLAN["simplex_tolerance"], "frozen route weights fail simplex fixture")
    return {"stock": by["logits"], "native": baseline, "dense": dense, "unscaled_support": a / s,
            "simplex_max_error": simplex}


def calibrate(evidence):
    current = evidence["native"]
    raw = evidence["unscaled_support"]
    ratio = np.mean(np.sum(current ** 2, axis=-1)) / np.mean(np.sum(raw ** 2, axis=-1))
    scale = float(np.sqrt(ratio))
    old.require(np.isfinite(scale) and scale > 0, "invalid unlabeled RMS scale")
    return scale


def mapping(evidence, M, scale):
    z_s = scale * evidence["unscaled_support"]
    A = M / scale
    z_v = z_s @ A
    invert = np.linalg.inv(A)
    algebraic_error = float(np.max(np.abs(z_v @ invert - z_s)))
    def maxerr(u, v):
        return float(np.max(np.abs(u - v)))
    native_error = maxerr(z_v, evidence["native"])
    inverse_native_error = maxerr(z_s, evidence["native"] @ invert)
    max_col_sum = np.linalg.norm(invert, ord=1)
    allowance = 1.001 * native_error * max_col_sum + PLAN["float64_tolerance"]
    old.require(algebraic_error <= PLAN["float64_tolerance"], "float64 feature inverse roundtrip failed")
    old.require(native_error <= PLAN["native_probability_tolerance"], "native value feature reconstruction failed")
    old.require(inverse_native_error <= allowance, "native inverse exceeds quantified rounding amplification")
    return z_s, z_v, A, {
        "algebraic_inverse_roundtrip_max_abs": algebraic_error,
        "actual_native_forward_reconstruction_max_abs": native_error,
        "actual_native_inverse_diagnostic_max_abs": inverse_native_error,
        "native_inverse_absolute_error_bound": float(allowance),
        "support_mean_squared_norm": float(np.mean(np.sum(z_s ** 2, axis=-1))),
        "native_mean_squared_norm": float(np.mean(np.sum(evidence["native"] ** 2, axis=-1))),
    }


def covariant_pair(stock, support, analytic_value, labels, A):
    """Two separate active 256-weight heads with analytically covariant updates."""
    n, width, dim = support.shape
    old.require(dim == 32 and stock.shape == (n, width, 8), "wrong episode-head geometry")
    ws, wv = (np.zeros((n, 8, 32), dtype=np.float64) for _ in range(2))
    old.require(ws.size == wv.size == n * 256, "wrong episode-head parameter count")
    result = np.empty((n, width, 8), dtype=np.float64)
    gram = A @ A.T
    abs_error = {"analytic_probability_max_abs": 0.0, "head_roundtrip_max_abs": 0.0}
    for t in range(width):
        us, uv = support[:, t], analytic_value[:, t]
        ps = old.softmax(stock[:, t] + np.einsum("ncd,nd->nc", ws, us))
        pv = old.softmax(stock[:, t] + np.einsum("ncd,nd->nc", wv, uv))
        abs_error["analytic_probability_max_abs"] = max(
            abs_error["analytic_probability_max_abs"], float(np.max(np.abs(ps - pv))))
        result[:, t] = ps
        target = old.EYE[labels[:, t]]
        ws *= PLAN["decay"]
        wv *= PLAN["decay"]
        ws += PLAN["step"] * (target - ps)[..., None] * (us @ gram)[:, None, :]
        wv += PLAN["step"] * (target - pv)[..., None] * uv[:, None, :]
        abs_error["head_roundtrip_max_abs"] = max(
            abs_error["head_roundtrip_max_abs"], float(np.max(np.abs(ws - wv @ A.T))))
    old.require(max(abs_error.values()) <= PLAN["float64_tolerance"], "covariant analytic trajectory did not roundtrip")
    return result, abs_error


def fidelity(evidence, panel, M, scale):
    support, analytic, A, checks = mapping(evidence, M, scale)
    p_cov, covariance = covariant_pair(evidence["stock"], support, analytic, panel.states[:, 1:], A)
    p_native = old.online(evidence["stock"], evidence["native"], panel.states[:, 1:],
                          PLAN["step"], PLAN["decay"])
    prob_error = float(np.max(np.abs(p_cov - p_native)))
    per_case = -np.sum(panel.emissions() * (np.log(p_cov) - np.log(p_native)), axis=-1)
    max_nll = float(np.max(np.abs(per_case)))
    old.require(prob_error <= PLAN["native_probability_tolerance"]
                and max_nll <= PLAN["native_expected_nll_tolerance"],
                "covariance did not reproduce the actual native probabilities and expected loss")
    return support, p_native, p_cov, {**checks, **covariance, "native_probability_max_abs": prob_error,
                                    "native_expected_nll_max_abs": max_nll}
