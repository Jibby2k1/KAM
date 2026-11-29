#!/usr/bin/env python3
"""Measure arithmetic limits of the verified four-unit SiLU binding construction."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

PROTOCOL = "kam-silu-binding-precision-v1"
DTYPES = (torch.bfloat16, torch.float32, torch.float64)
SCALES = tuple(range(-16, 17))
GAPS = tuple(range(25))


def activations(a, b):
    plus, minus = a + b, a - b
    return F.silu(torch.stack((plus, -plus, minus, -minus), dim=-1))


def score(h):
    return (h[:, 0] + h[:, 1]) - (h[:, 2] + h[:, 3])


def measure(device):
    rows = torch.tensor([(scale, gap, a, b) for scale in SCALES for gap in GAPS
                         for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))], device=device)
    x = rows[:, 2] * torch.exp2(rows[:, 0].double())
    y = rows[:, 3] * torch.exp2((rows[:, 0] - rows[:, 1]).double())
    gold = (rows[:, 2] * rows[:, 3]).sign()
    gaps = rows[:, 1]
    result = {}
    for dtype in DTYPES:
        a, b = x.to(dtype), y.to(dtype)
        hidden = activations(a, b)
        assert torch.isfinite(hidden).all()
        wide = torch.float32 if dtype == torch.bfloat16 else torch.float64
        results = {"four_silu": score(hidden), "wide_output_accumulation": score(hidden.to(wide)),
                   "wide_hidden_compute": score(activations(a.to(wide), b.to(wide))).to(dtype),
                   "direct_product": a * b}
        result[str(dtype).removeprefix("torch.")] = {}
        for label, values in results.items():
            signs = values.sign()
            panels = {}
            for label_, subset in (("all", torch.ones_like(gaps, dtype=torch.bool)),
                                   ("0–3", gaps <= 3), ("4–7", (gaps >= 4) & (gaps <= 7)),
                                   ("8–11", (gaps >= 8) & (gaps <= 11)), ("12–24", gaps >= 12)):
                signed = signs[subset]
                records = {"rows": int(subset.sum()), "correct": int((signed == gold[subset]).sum()),
                           "ties": int((signed == 0).sum()), "incorrect": int((signed == -gold[subset]).sum())}
                assert sum(records[k] for k in ("correct", "ties", "incorrect")) == records["rows"]
                panels[label_] = records
            result[str(dtype).removeprefix("torch.")][label] = panels
    return {"protocol": PROTOCOL, "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "torch": str(torch.__version__), "scales": [SCALES[0], SCALES[-1]], "magnitude_gap": [GAPS[0], GAPS[-1]],
            "examples": len(rows), "scores": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = parser.parse_args()
    a.output.write_text(json.dumps(measure(a.device), sort_keys=True, indent=2) + "\n")
