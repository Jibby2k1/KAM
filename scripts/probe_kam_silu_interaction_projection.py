#!/usr/bin/env python3
"""Separate learned offset, odd drift, and interaction in the SiLU binding probe."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from probe_kam_silu_magnitude_transfer import EVAL_QUARTETS, SEEDS, TRAIN_QUARTETS, fit, inputs, score, shifted_panels

PROTOCOL = "kam-silu-interaction-projection-v1"


def folded_readout(head):
    source = head.inward.weight
    flip = torch.tensor((-1, 1), dtype=source.dtype)
    inward = torch.cat((source, -source, source * flip, -(source * flip)), dim=0)
    target = head.outward.weight / 4
    outward = torch.cat((target, target, -target, -target), dim=-1)

    def compiled(x):
        return F.linear(F.silu(F.linear(x, inward)), outward).squeeze(-1)

    return compiled


def run(earlier):
    torch.set_num_threads(1)
    old = json.loads(earlier.read_bytes())
    result = {}
    for seed in SEEDS:
        arms, losses = fit(inputs(seed, TRAIN_QUARTETS), seed)
        head = arms["silu"]
        prior = old["results"][str(seed)]["train_loss"]
        assert {a: {str(k): v for k, v in rows.items()} for a, rows in losses.items()} == prior
        base = inputs(seed + 2_000_000, EVAL_QUARTETS)
        cases = shifted_panels(base)
        with torch.inference_mode():
            offset = head(torch.zeros(2, dtype=base.dtype))

            def centered(x):
                return head(x) - offset

            def jointly_even(x):
                return (head(x) + head(-x)) / 2 - offset

            def interaction(x):
                flip = torch.tensor((-1, 1), dtype=x.dtype)
                return (head(x) + head(-x) - head(x * flip) - head(-(x * flip))) / 4

            arms = {"original": head, "centered": centered, "jointly_even_centered": jointly_even,
                    "interaction_only": interaction}
            rows = {panel: {a: score(f, x) for a, f in arms.items()} for panel, x in cases.items()}
            compiled = folded_readout(head)
            delta = {}
            for panel, x in cases.items():
                explicit, folded = interaction(x), compiled(x)
                torch.testing.assert_close(folded, explicit, rtol=0, atol=1e-10)
                assert torch.equal(folded.sign(), explicit.sign())
                delta[panel] = float((folded - explicit).abs().max())
        result[seed] = {"score_offset": float(offset), "holdout": rows,
                        "folded_max_abs_delta": delta}
    total = {}
    for panel, row in next(iter(result.values()))["holdout"].items():
        total[panel] = {arm: sum(v["holdout"][panel][arm]["complete_quartets"] for v in result.values()) for arm in row}
    return {"protocol": PROTOCOL, "holdout_seed_offset": 2_000_000, "results": result, "complete_quartets": total}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("earlier", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    a.output.write_text(json.dumps(run(a.earlier), sort_keys=True, indent=2) + "\n")
