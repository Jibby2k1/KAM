#!/usr/bin/env python3
"""Test learned SiLU binding on disjoint additive coordinates and magnitude shifts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

PROTOCOL = "kam-silu-magnitude-transfer-v1"
SEEDS = (731201, 731211, 731221, 731231, 731241)
STEPS = 512
HIDDEN = 4
TRAIN_QUARTETS = 256
EVAL_QUARTETS = 256
SIGNS = torch.tensor(((1., 1.), (1., -1.), (-1., 1.), (-1., -1.)), dtype=torch.float64)


def inputs(seed, count, log_radius=1):
    generator = torch.Generator().manual_seed(seed)
    # Equal weight per logarithmic interval from one-half to two.
    log_magnitude = torch.rand((count, 2), dtype=torch.float64, generator=generator) * 2 - 1
    magnitudes = torch.exp2(log_magnitude * log_radius)
    return magnitudes[:, None] * SIGNS


class QueryScore(nn.Module):
    def __init__(self, nonlinear):
        super().__init__()
        self.inward = nn.Linear(2, HIDDEN, bias=False, dtype=torch.float64)
        self.outward = nn.Linear(HIDDEN, 1, dtype=torch.float64)
        self.nonlinear = nonlinear

    def forward(self, x):
        h = self.inward(x)
        return self.outward(F.silu(h) if self.nonlinear else h).squeeze(-1)


def targets(data):
    return data.prod(-1).sign()


def loss(score, sign):
    return F.softplus(-score * sign).mean()


def fit(data, seed):
    torch.manual_seed(seed)
    affine = QueryScore(False)
    silu = QueryScore(True)
    silu.load_state_dict(affine.state_dict())
    assert sum(p.numel() for p in affine.parameters()) == sum(p.numel() for p in silu.parameters()) == 13
    arms = {"linear": affine, "silu": silu}
    gold = targets(data)
    learning = {}
    for name, head in arms.items():
        optimizer = torch.optim.AdamW(head.parameters(), lr=.03, weight_decay=.01)
        curve = {}
        for step in range(STEPS + 1):
            nll = loss(head(data), gold)
            if step in (0, 32, 128, 256, STEPS):
                curve[step] = float(nll.detach())
            if step < STEPS:
                optimizer.zero_grad(set_to_none=True)
                nll.backward()
                optimizer.step()
        learning[name] = curve
    return arms, learning


def witness(data):
    x, y = data.unbind(-1)
    plus, minus = x + y, x - y
    return F.silu(plus) + F.silu(-plus) - F.silu(minus) - F.silu(-minus)


def shifted_panels(base):
    return {"in_range": base, "shared_scale_1_over_8": base / 8, "shared_scale_8": base * 8,
            "first_cue_1_over_32": base * torch.tensor((1 / 32, 1), dtype=base.dtype),
            "second_cue_1_over_32": base * torch.tensor((1, 1 / 32), dtype=base.dtype)}


@torch.inference_mode()
def score(f, data):
    signed = f(data) * targets(data)
    correct = signed > 0
    return {"quartets": len(data), "correct_views": int(correct.sum()), "tied_views": int((signed == 0).sum()),
            "complete_quartets": int(correct.all(-1).sum()), "nll": float(F.softplus(-signed).mean())}


def run():
    torch.set_num_threads(1)
    result = {}
    for seed in SEEDS:
        data = inputs(seed, TRAIN_QUARTETS)
        arms, curve = fit(data, seed)
        base = inputs(seed + 1000000, EVAL_QUARTETS)
        panels = shifted_panels(base)
        outputs = {key: {name: score(head, values) for name, head in
                         {**arms, "explicit_silu_witness": witness}.items()} for key, values in panels.items()}
        assert all(v["linear"]["complete_quartets"] == 0 for v in outputs.values())
        assert all(v["explicit_silu_witness"]["complete_quartets"] == EVAL_QUARTETS for v in outputs.values())
        result[seed] = {"train_loss": curve, "holdout": outputs}
    aggregated = defaultdict(dict)
    for panel, outputs in next(iter(result.values()))["holdout"].items():
        for arm in outputs:
            aggregate = {}
            for field in ("complete_quartets", "correct_views", "tied_views"):
                aggregate[field] = sum(row["holdout"][panel][arm][field] for row in result.values())
            aggregated[panel][arm] = aggregate
    return {"protocol": PROTOCOL, "cpu_dtype": "float64", "optimizer": "AdamW", "lr": .03,
            "steps": STEPS, "train_quartets_per_seed": TRAIN_QUARTETS, "holdout_quartets_per_seed": EVAL_QUARTETS,
            "seeds": list(SEEDS), "results": result, "aggregates": dict(aggregated)}


def augmentation():
    torch.set_num_threads(1)
    results = {}
    for seed in SEEDS:
        base = inputs(seed + 3_000_000, EVAL_QUARTETS)
        cases = shifted_panels(base) | {"shared_scale_1_over_64": base / 64}
        rows = {}
        for name, radius in (("narrow", 1), ("wide", 3)):
            heads, curve = fit(inputs(seed, TRAIN_QUARTETS, radius), seed)
            rows[name] = {"train_loss": curve["silu"],
                          "holdout": {panel: score(heads["silu"], x) for panel, x in cases.items()}}
        results[seed] = rows
    counts = {panel: {name: sum(r[name]["holdout"][panel]["complete_quartets"] for r in results.values())
                      for name in ("narrow", "wide")} for panel in cases}
    return {"protocol": "kam-silu-magnitude-augmentation-v1", "steps": STEPS, "radii": {"narrow": 1, "wide": 3},
            "holdout_seed_offset": 3_000_000, "results": results, "complete_quartets": counts}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--augmentation", action="store_true")
    a = p.parse_args()
    output = augmentation() if a.augmentation else run()
    a.output.write_text(json.dumps(output, sort_keys=True, indent=2) + "\n")
