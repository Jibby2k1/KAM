"""Sharp transport and direct projected-ball checks on frozen Llama attention banks."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

import numpy as np

from score_geometry import tilted_distribution

BUDGET_FRACTIONS = (.001, .002, .005, .01, .1)
LAYERS = (0, 16, 30)
INPUT_SEED = 781862
STEP = 1 / 512
COLUMNS = (
    "original_nominal_gap", "original_remaining_gap",
    "sharp_nominal_gap", "sharp_remaining_gap",
    "quadratic_nominal_gap", "quadratic_rounded_gap",
    "original_target_error", "original_competing_write_error",
    "sharp_target_error", "sharp_competing_write_error",
)
GAP_COLUMNS = COLUMNS[:6]


def norm(x):
    return float(np.linalg.norm(x))


def rounding(x, step):
    return np.rint(x / step) * step


def probability(scores):
    return tilted_distribution(np.full(len(scores), 1 / len(scores)), scores)


def original_l1(oscillation):
    if oscillation >= np.log(3.):
        return 2.
    return float(np.expm1(oscillation))


def sharp_l1(oscillation):
    return float(2 * np.tanh(oscillation / 4))


def key_diameter(keys):
    """Calculate the largest pairwise Euclidean key separation."""
    largest = 0.
    for start in range(0, len(keys), 32):
        delta = keys[start:start+32, None] - keys[None, :]
        largest = max(largest, float(np.einsum("ijk,ijk->ij", delta, delta).max()))
    return float(np.sqrt(largest))


def quadratic_terms(keys, projected, query, scale, target):
    """Evaluate the Lean projected-ball bound along the radial-to-anchor direction."""
    stock = probability(scale * (keys @ query))
    anchor = stock @ projected
    displacement = target - anchor
    distance = norm(displacement)
    if distance == 0.:
        return 0., 0., 0.
    u = displacement / distance
    payoffs = projected @ u
    weighted = stock * (payoffs - stock @ payoffs)
    gradient = scale * (weighted @ (keys - stock @ keys))
    score_diameter = scale * key_diameter(keys)
    curvature_upper = float(np.ptp(payoffs)) * score_diameter**2 / 8
    return distance, norm(gradient), curvature_upper


def direct_gap(terms, query_budget):
    distance, slope, curvature = terms
    return max(0., distance - slope*query_budget - curvature*query_budget**2)


def drift_bounds(keys, values, projection, query, scale):
    new_keys = rounding(keys, STEP)
    new_values = rounding(values, STEP)
    new_projection = rounding(projection, STEP / 8)
    projected = values @ projection.T
    projected_new = new_values @ new_projection.T
    theta = new_keys - keys
    key_r = float(np.linalg.norm(keys - keys.mean(axis=0), axis=1).max())
    delta_key = float(np.linalg.norm(theta, axis=1).max())
    value_center = projected.mean(axis=0)
    radius = float(np.linalg.norm(projected - value_center, axis=1).max())
    delta_value = float(np.linalg.norm(projected - projected_new, axis=1).max())
    baseline = probability((keys @ query)*scale) @ projected
    metric = np.linspace(.5, 1.5, keys.shape[1])
    score = -.5 * (((keys - query)**2) @ metric) * scale
    moved = -.5 * (((new_keys - query)**2) @ metric) * scale
    target = probability(score) @ projected
    changed_target = probability(moved) @ projected_new
    observed_center = norm(baseline - probability((new_keys @ query)*scale) @ projected_new)
    nominal = quadratic_terms(keys, projected, query, scale, target)
    rounded = quadratic_terms(new_keys, projected_new, query, scale, changed_target)
    rows = []
    radial_oscillation = float(np.ptp(moved - score))
    original_target_error = radius * original_l1(radial_oscillation) + delta_value
    sharp_target_error = radius * sharp_l1(radial_oscillation) + delta_value
    assert norm(changed_target - target) <= sharp_target_error + 1e-10
    for fraction in BUDGET_FRACTIONS:
        R = fraction * norm(query)
        stock_oscillation = 2*R*scale*key_r
        original_gap = max(0., nominal[0] - radius*original_l1(stock_oscillation))
        sharp_gap = max(0., nominal[0] - radius*sharp_l1(stock_oscillation))
        oscillation = float(np.ptp(scale*(theta @ query))) + 2*scale*R*delta_key
        original_write_error = radius * original_l1(oscillation) + delta_value
        sharp_write_error = radius * sharp_l1(oscillation) + delta_value
        original_remaining = max(0., original_gap-original_target_error-original_write_error)
        sharp_remaining = max(0., sharp_gap-sharp_target_error-sharp_write_error)
        assert observed_center <= sharp_write_error + 1e-10
        assert original_remaining <= sharp_remaining + 1e-10
        rows.append((original_gap, original_remaining, sharp_gap, sharp_remaining,
                     direct_gap(nominal, R), direct_gap(rounded, R),
                     original_target_error, original_write_error,
                     sharp_target_error, sharp_write_error))
    return rows


def summarize(data):
    data = np.asarray(data)
    if data.ndim != 3 or data.shape[1:] != (len(BUDGET_FRACTIONS), len(COLUMNS)) or not np.isfinite(data).all():
        raise ValueError("invalid robustness aggregate")
    gaps = data[:, :, :len(GAP_COLUMNS)]
    return {"n": len(data), "counts_over_1e-10": (gaps > 1e-10).sum(axis=0).tolist(),
            "counts_over_0": (gaps > 0).sum(axis=0).tolist(), "mean": data.mean(axis=0).tolist(),
            "min_nonzero_margin": [[float(piece[piece > 0].min()) if np.any(piece > 0) else None
                                    for piece in grid.T] for grid in gaps.transpose(1, 0, 2)]}


def main():
    import torch
    from kam_adapter_preservation import load_registered_model, model_identity
    from native_fisher import AttentionSite

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    model, _ = load_registered_model(args.root)
    model_id, revision, _ = model_identity(args.root)
    rng = torch.Generator().manual_seed(INPUT_SEED)
    source = torch.randint(128, 2048, (4, 256), generator=rng).cuda()
    groups = {}
    with torch.inference_mode():
        for layer in LAYERS:
            site = AttentionSite(model, layer)
            values = []
            for control in source:
                _, bank = site.forward(control[None], capture=True, final_logits_only=True)
                k, v, _, q, scale, _ = bank
                w = site.projection.weight[:, :v.shape[1]].double().cpu().numpy()
                values.append(drift_bounds(k, v, w, q, scale))
            groups[str(layer)] = values
    receipt = {"job": os.environ.get("SLURM_JOB_ID"), "model": model_id, "revision": revision,
               "generated_only": True, "generated_input_seed": INPUT_SEED,
               "role": "frozen trained-bank sharp and direct perturbation applicability",
               "precision": "FP64 diagnostic evaluation of real inequalities, no directed rounding",
               "captured_layers": list(LAYERS), "inputs_per_layer": len(source),
               "query_radius_fractions": list(BUDGET_FRACTIONS), "fixed_point_step": STEP,
               "columns": list(COLUMNS), "gap_columns": list(GAP_COLUMNS),
               "aggregate": summarize([row for layer in groups.values() for row in layer]),
               "by_layer": {layer: summarize(values) for layer, values in groups.items()}}
    with args.out.open("x") as out:
        json.dump(receipt, out, sort_keys=True, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
