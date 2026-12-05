"""Measure a fixed older-field contrast through the learned front-end state."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from gap_model import FRONTS, build
from gap_panel import assemble
from raw_base import amp, atomic_json
from raw_labels import AGES, ARCH, OBJECTIVES, SEEDS, tensors


@torch.inference_mode()
def measure(net, row, device, front):
    x, y, gold, _, _ = tensors(row.view, device)
    at = torch.arange(len(x), device=device)
    old = torch.from_numpy(row.query_old).to(device)[at // 8]
    donor = at ^ torch.where(x[at, old] < 24, 4, 2)
    assert (x[at, old] != x[donor, old]).all()
    assert (y[at] + y[donor] == 1).all()
    assert (gold[at] != gold[donor]).all()
    assert ((x != x[donor]).sum(-1) == 1).all()
    left = []
    right = []
    mixer = net.token_embedding
    try:
        mixer.capture = True
        for query, alternate in zip(x.split(128), x[donor].split(128), strict=True):
            with amp(device):
                mixer(query)
                left.append(mixer.contribution.float().cpu())
                mixer(alternate)
                right.append(mixer.contribution.float().cpu())
    finally:
        mixer.capture = False
        mixer.contribution = None
    u, v = torch.cat(left), torch.cat(right)
    distance = torch.linalg.vector_norm(u-v, dim=-1)
    norm = (torch.linalg.vector_norm(u, dim=-1) + torch.linalg.vector_norm(v, dim=-1)) / 2
    assert (distance[at.cpu(), old.cpu()] == 0).all()
    if front == "local":
        assert (distance[:, -1] == 0).all()
    aligned = {}
    rows = at.cpu()
    for lag in range(11):
        lag_positions = old.cpu() + lag
        valid = lag_positions < x.shape[-1]
        part = distance[rows[valid], lag_positions[valid]]
        level = norm[rows[valid], lag_positions[valid]]
        mean = part.double().mean().item()
        scale = level.double().mean().item()
        aligned[lag] = {"inputs": int(valid.sum()), "mean_distance": mean, "mean_norm": scale,
                        "relative": mean / scale if scale > 0 else 0.}
    return {"lag": aligned, "marker_mean_distance": distance[:, -1].double().mean().item(),
            "marker_mean_norm": norm[:, -1].double().mean().item()}


def main(root, seed, front, short):
    device = torch.device("cpu" if short else "cuda")
    panel = assemble(13 if short else 128, 683209, "test", shifts=("query_long",))["query_long"]
    home = root / str(seed) / front
    fit = json.loads((home / "fit.safe.json").read_text())
    arms = {}
    for arm in ARCH:
        arms[arm] = {}
        for obj in OBJECTIVES:
            net = build(seed, arm, front).to(device).eval()
            trace = {}
            for step in (0, 2, 4) if short else AGES:
                ck = torch.load(home / f"{arm}-{obj}-{step}.pt", weights_only=True, map_location="cpu")
                assert ck["stamp"] == (seed, front, arm, obj, step, fit["seals"]["train"])
                net.load_state_dict(ck["model"])
                trace[step] = measure(net, panel, device, front)
            arms[arm][obj] = trace
    atomic_json(home / "signal.safe.json", {"panel": panel.digest(), "arms": arms})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("seed", type=int, choices=SEEDS)
    cli.add_argument("front", choices=FRONTS)
    cli.add_argument("--short", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    main(args.root, args.seed, args.front, args.short)
