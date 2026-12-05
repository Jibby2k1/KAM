"""Evaluate a calibrated prefix cache on frozen neural next-byte checkpoints."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from byte_model import ARCH, BATCH, SEEDS
from driver import score, token_losses
from fit_aux import wire_rows
from ordinary import calibrate, mixer
from raw_base import amp, atomic_json
from state_geometry import load

AGES = (256, 1024, 4096)
FRONTS = ("local6", "recurrent")


@torch.inference_mode()
def word_probs(net, rows, device):
    x = torch.from_numpy(rows).to(device)
    sequence = []
    for batch in x.split(BATCH):
        batch = batch.long()
        with amp(device):
            logits = net(batch[:, :-1])
        sequence.append(token_losses(logits, batch[:, 1:]).double().cpu())
    columns = torch.cat(sequence)
    sample, _ = score(net, x[:BATCH], device)
    np.testing.assert_array_equal(columns[:BATCH].sum(1).numpy(), sample)
    result = np.exp(-columns.numpy())
    assert np.isfinite(result).all() and ((result > 0.) & (result <= 1.)).all()
    return result


def grade(p, part, count_weights, const, adjusted):
    q, wrong, cells = (part[v] for v in ("p", "control", "cells"))
    _, article = np.unique(part["groups"], return_inverse=True)
    inverse = np.broadcast_to(article[:, None], q.shape)
    a = -np.log(p)
    weights = adjusted[cells]
    models = {"native": a, "count_gate": mixer(p, q, count_weights[cells]),
              "neural_constant": mixer(p, q, const * (cells > 0)),
              "neural_gate": mixer(p, q, weights), "rotated": mixer(p, wrong, weights)}
    masks = {"all": np.ones_like(cells, dtype=bool), "cache_active": cells > 0,
             "supported": q > 0, "unsupported": (cells > 0) & (q == 0), "other": ~part["alpha"]}
    out = {}
    for key, mask in masks.items():
        groups = inverse[mask]
        n = int(article.max() + 1)
        out[key] = {"targets": np.bincount(groups, minlength=n).tolist(),
                    "loss": {mode: np.bincount(groups, weights=l[mask], minlength=n).tolist()
                             for mode, l in models.items()}}
    return out


def main(panels, rows, seed, out, device):
    files = json.loads((panels / "panels.safe.json").read_text())
    count_weights = np.asarray(files["count_weights"])
    parts = {key: wire_rows(panels / f"{key}-private.npz", f["sha256"]) for key, f in files["sources"].items()}
    result = {}
    for front in FRONTS:
        loc = rows / str(seed) / front / "ordinary"
        fit = json.loads((loc / "fit.safe.json").read_text())
        assert fit["tape_sha256"] == files["tape_sha256"]
        for arm in ARCH:
            timeline = {}
            for age in AGES:
                net = load(rows, seed, front, "ordinary", arm, age, fit, device)
                p = {name: word_probs(net, wire["rows"], device) for name, wire in parts.items()}
                dev = parts["validation"]
                weight, weights, extra = calibrate(p["validation"], dev["p"], dev["cells"])
                metrics = {key: grade(p[key], parts[key], count_weights, weight, weights) for key in ("fresh", "test")}
                timeline[age] = {"constant": weight, "weights": weights.tolist(), "fit": extra, "metrics": metrics}
            result[f"{front}/{arm}"] = timeline
    atomic_json(out, {"seed": seed, "panels": files, "cells": result})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("panels", type=Path)
    p.add_argument("rows", type=Path)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    d = torch.device("cuda")
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        main(args.panels, args.rows, args.seed, args.output, d)
