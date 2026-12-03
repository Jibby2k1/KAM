"""Analyze the represented rounded head banks from the generated Llama replay."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from math import inf, nextafter
import os
from pathlib import Path

import numpy as np

from outward_write_gap import certify_write_gap
from robust_capture_sharp import BUDGET_FRACTIONS, INPUT_SEED, LAYERS, STEP, probability, rounding


def safe_float(real_lower):
    rounded = float(real_lower)
    return nextafter(rounded, -inf) if Fraction.from_float(rounded) > real_lower else rounded


def analyze_bank(keys, values, projection, query, scale, data_pin):
    keys = rounding(keys, STEP)
    values = rounding(values, STEP)
    projection = rounding(projection, STEP / 8)
    metric = np.linspace(.5, 1.5, keys.shape[1])
    for item in (keys, values, projection, query, scale, metric):
        data_pin.update(np.ascontiguousarray(item, dtype="<f8").tobytes())

    projected = values @ projection.T
    target = probability(-.5 * (((keys - query)**2) @ metric) * scale) @ projected
    anchor = probability((keys @ query) * scale) @ projected
    direction = target - anchor
    if not direction.any():
        return [Fraction()] * len(BUDGET_FRACTIONS)
    fractions = [max(Fraction(str(value)), Fraction.from_float(value)) for value in BUDGET_FRACTIONS]
    gaps = certify_write_gap(keys, values, projection, query, scale, metric, direction, fractions)
    return [max(Fraction(), gaps[fraction]) for fraction in fractions]


def summarize(banks):
    return [{"positive": sum(gap > 0 for gap in radius),
             "mean_lower_bound": safe_float(sum(radius) / len(radius)),
             "minimum_positive_lower_bound": safe_float(min(gap for gap in radius if gap > 0))
             if any(gap > 0 for gap in radius) else None}
            for radius in zip(*banks, strict=True)]


def main():
    import torch
    from kam_adapter_preservation import load_registered_model, model_identity
    from native_fisher import AttentionSite

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.out.parent.stat().st_mode & 0o077:
        raise ValueError("write the aggregate receipt in an owner-only directory")
    model, _ = load_registered_model(args.root)
    model_id, revision, _ = model_identity(args.root)
    rng = torch.Generator().manual_seed(INPUT_SEED)
    source = torch.randint(128, 2048, (4, 256), generator=rng).cuda()
    banks_by_layer = {}
    data_pin = sha256()
    with torch.inference_mode():
        for layer in LAYERS:
            site = AttentionSite(model, layer)
            layer_banks = []
            for row in source:
                _, bank = site.forward(row[None], capture=True, final_logits_only=True)
                keys, values, _, query, scale, _ = bank
                projection = site.projection.weight[:, :values.shape[1]].double().cpu().numpy()
                layer_banks.append(analyze_bank(keys, values, projection, query, scale, data_pin))
            banks_by_layer[str(layer)] = layer_banks
    all_banks = [bank for group in banks_by_layer.values() for bank in group]
    receipt = {
        "study": "kam-llama-rounded-write-gap-outward-v1",
        "job": os.environ.get("SLURM_JOB_ID"), "model": model_id, "revision": revision,
        "generated_only": True, "generated_input_seed": INPUT_SEED, "represented_bank_sha256": data_pin.hexdigest(),
        "query_radius_fractions": list(BUDGET_FRACTIONS), "captured_layers": list(LAYERS),
        "radius_convention": "larger of exact decimal and represented binary64 fraction",
        "key_value_step": STEP, "output_projection_step": STEP / 8,
        "banks": len(all_banks), "aggregate": summarize(all_banks),
        "by_layer": {layer: summarize(banks) for layer, banks in banks_by_layer.items()},
    }
    with args.out.open("x") as output:
        json.dump(receipt, output, sort_keys=True, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
