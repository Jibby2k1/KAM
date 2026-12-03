"""Evaluate the write-gap stability bound on an observed frozen Llama bank."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

import numpy as np
import torch

from kam_adapter_preservation import load_registered_model, model_identity
from native_fisher import AttentionSite
from score_geometry import tilted_distribution

BUDGET_FRACTIONS = (.001, .01, .1)
STEP = 1 / 512


def norm(x):
    return float(np.linalg.norm(x))


def rounding(x, step):
    return np.rint(x / step) * step


def reference_write(keys, values, query, scale):
    p = tilted_distribution(np.full(len(keys), 1 / len(keys)), (keys @ query) * scale)
    return p @ values


def drift_bounds(keys, values, projection, query, scale):
    # Measured deterministic perturbation of represented operands.
    new_k = rounding(keys, STEP)
    new_v = rounding(values, STEP)
    new_proj = rounding(projection, STEP / 8)
    projected, projected_new = values @ projection.T, new_v @ new_proj.T
    theta = new_k - keys
    key_r = float(np.linalg.norm(keys - keys.mean(axis=0), axis=1).max())
    delta_key = float(np.linalg.norm(theta, axis=1).max())
    value_center = projected.mean(axis=0)
    radius = float(np.linalg.norm(projected - value_center, axis=1).max())
    delta_value = float(np.linalg.norm(projected - projected_new, axis=1).max())
    baseline = reference_write(keys, projected, query, scale)
    beta = np.linspace(.5, 1.5, keys.shape[1])
    # Radial target shares the same base bank and output map in each lane.
    score = -.5 * (((keys - query)**2) @ beta) * scale
    moved = -.5 * (((new_k - query)**2) @ beta) * scale
    unit = np.full(len(keys), 1 / len(keys))
    target = tilted_distribution(unit, score) @ projected
    changed_target = tilted_distribution(unit, moved) @ projected_new
    target_error = radius * min(2., float(np.expm1(np.ptp(moved - score)))) + delta_value
    rows = []
    for fraction in BUDGET_FRACTIONS:
        R = fraction * norm(query)
        base_envelope = radius * min(2., float(np.expm1(2*R*scale*key_r)))
        nominal_gap = max(0., norm(target-baseline) - base_envelope)
        oscillation = float(np.ptp(scale*(theta @ query))) + 2*scale*R*delta_key
        write_error = radius * min(2., float(np.expm1(oscillation))) + delta_value
        rows.append((nominal_gap, max(0., nominal_gap-target_error-write_error),
                     target_error, write_error))
    observed_center = norm(baseline - reference_write(new_k, projected_new, query, scale))
    assert observed_center <= rows[0][3] + 1e-10
    assert norm(changed_target - target) <= target_error + 1e-10
    return rows


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    model, _ = load_registered_model(args.root)
    model_id, revision, _ = model_identity(args.root)
    rng = torch.Generator().manual_seed(781862)
    source = torch.randint(128, 2048, (4, 256), generator=rng).cuda()
    values = []
    with torch.inference_mode():
        for layer in (0, 16, 30):
            site = AttentionSite(model, layer)
            for control in source:
                _, bank = site.forward(control[None], capture=True, final_logits_only=True)
                k, v, _, q, scale, _ = bank
                w = site.projection.weight[:, :v.shape[1]].double().cpu().numpy()
                values.append(drift_bounds(k, v, w, q, scale))
    data = np.asarray(values)
    receipt = {"job": os.environ.get("SLURM_JOB_ID"), "model": model_id, "revision": revision,
               "generated_only": True, "role": "frozen-bank perturbation applicability",
               "precision": "float64 diagnostic evaluation of proved real inequalities",
               "query_radius_fractions": list(BUDGET_FRACTIONS), "fixed_point_step": STEP,
               "counts": (data[:, :, :2] > 0).sum(axis=0).tolist(),
               "columns": ["nominal_gap", "remaining_gap", "target_error", "competing_write_error"],
               "mean": data.mean(axis=0).tolist(), "n":len(data)}
    with args.out.open("x") as out:
        json.dump(receipt, out, sort_keys=True, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
