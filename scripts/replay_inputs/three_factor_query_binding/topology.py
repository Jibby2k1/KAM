"""Evaluate score regions, anchor connections and learned directions."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import generate_binary_structure, label
import torch

from run import ARMS, LANES, MASKS, SEEDS, Head, WIDTH, HIDDEN, basis, rng, serialize, tensor_digest


AGES = (0, 16, 64, 128, 256, 512)
THRESHOLDS = (0., .05, .2)
NUISANCE = ("zero", "positive", "negative")
NEIGHBORHOOD = generate_binary_structure(3, 1)
SIGNS = list(product((-1, 1), repeat=3))


def load_state(folder, lock, seed, lane, arm):
    identity = f"{seed}-{lane}-{arm}"
    path = folder/f"{identity}.pt"
    card = lock["records"][identity]
    assert sha256(path.read_bytes()).hexdigest() == card["sha256"]
    weights = torch.load(path, map_location="cpu", weights_only=True)
    assert all(tensor_digest(weights[age]) == card["tensor_shas"][str(age)] for age in AGES)
    return weights


def field_input(grid, chart, noise, lane):
    axes = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1)
    factors = axes.reshape(-1, 3)
    first = factors.copy()
    multiplier = factors[:, 2].copy() if lane == "split" else np.ones(len(factors))
    if lane == "split":
        first[:, 2] = 0
    coordinates = np.concatenate((first, np.broadcast_to(noise, (len(factors), WIDTH-3))), axis=-1)
    return torch.from_numpy(coordinates @ chart), torch.from_numpy(multiplier)


def anchors(grid, sign):
    where = [int(np.argmin(abs(grid-s*1.35))) for s in (-1, 1)]
    assert max(abs(abs(grid[i])-1.35) for i in where) < 1e-12
    return [tuple(where[int(s > 0)] for s in cell) for cell in SIGNS if np.prod(cell) == sign]


def threshold_summary(field, grid):
    rms = float(np.sqrt(np.mean(field**2)))
    result = {}
    for sign in (1, -1):
        region = sign*field
        positions = anchors(grid, sign)
        metrics = {}
        for cut in THRESHOLDS:
            active = region > max(1e-9, cut*rms)
            labels, count = label(active, structure=NEIGHBORHOOD)
            found = [int(labels[item]) for item in positions if labels[item] > 0]
            groups = len(set(found))
            metrics[str(cut)] = {"components": int(count), "anchor_components": groups,
                                 "active_anchors": len(found), "unanchored_components": int(count)-groups,
                                 "active_fraction": float(active.mean())}
        result[str(sign)] = metrics
    return {"rms": rms, "thresholds": result}


def anchor_merges(field, grid, sign):
    """Union the active vertices in decreasing score order and record bottlenecks."""
    signed = sign*field.ravel()
    width = len(grid)
    layer = width*width
    roots = np.full(len(signed), -1, dtype=np.int64)
    bits = np.zeros(len(signed), dtype=np.int8)
    anchor_positions = {np.ravel_multi_index(item, field.shape): 1<<i for i, item in enumerate(anchors(grid, sign))}
    pairs = list(product(range(4), repeat=2))
    merges = {(i, j): None for i, j in pairs if i < j}

    def root(index):
        while roots[index] != index:
            roots[index] = roots[roots[index]]
            index = roots[index]
        return index

    order = np.flatnonzero(signed > 1e-9)
    for index in order[np.argsort(signed[order], kind="stable")[::-1]]:
        index = int(index)
        roots[index] = index
        bits[index] = anchor_positions.get(index, 0)
        i, residue = divmod(index, layer)
        j, k = divmod(residue, width)
        candidates = (index-layer if i else -1, index+layer if i+1<width else -1,
                      index-width if j else -1, index+width if j+1<width else -1,
                      index-1 if k else -1, index+1 if k+1<width else -1)
        for adjacent in candidates:
            if adjacent < 0 or roots[adjacent] < 0:
                continue
            a, b = root(index), root(adjacent)
            if a == b:
                continue
            previous, incoming = int(bits[a]), int(bits[b])
            if previous and incoming:
                for (left, right), height in merges.items():
                    if height is None and (((previous >> left)&1 and (incoming >> right)&1)
                                           or ((previous >> right)&1 and (incoming >> left)&1)):
                        merges[left, right] = float(signed[index])
            roots[b] = a
            bits[a] = previous | incoming
    return {f"{i}-{j}": value for (i, j), value in merges.items()}


def model_direction(model, chart, native, arm):
    queries, multiplier = native
    w = model.inward.cpu().numpy() @ chart.T
    norms = np.linalg.norm(w, axis=1)
    directions = np.concatenate((w[:, :3], np.linalg.norm(w[:, 3:], axis=1, keepdims=True)), axis=1)/norms[:, None]
    contribution = float(model.outward.norm())
    features = (model.terms(queries) @ MASKS[ARMS.index(arm)])*multiplier[:, None]
    individual = features.square().mean(dim=0).sqrt()*model.outward.abs()
    order = torch.argsort(individual, descending=True, stable=True)
    return {"direction_cosines": directions[order.numpy()].tolist(),
            "output_weights": model.outward[order].tolist(), "output_weight_norm": contribution,
            "unit_score_rms": individual[order].tolist()}


@torch.no_grad()
def run(checkpoints, fit_sha, output, atlas_path):
    raw = (checkpoints/"fit.lock.json").read_bytes()
    assert sha256(raw).hexdigest() == fit_sha
    lock = json.loads(raw)
    result, atlas = {}, {}
    model = Head(torch.zeros((HIDDEN, WIDTH), dtype=torch.float64))
    for width in (33, 49):
        grid = np.linspace(-1.8, 1.8, width)
        factors = np.meshgrid(grid, grid, grid, indexing="ij")
        oracle = np.prod(np.stack(factors), axis=0)
        measured = {"oracle": threshold_summary(oracle, grid), "fits": {}}
        for seed in SEEDS:
            chart = basis(seed)
            noise = rng(seed, 47).normal(scale=.48, size=WIDTH-3)
            for lane in LANES:
                inputs = {name: field_input(grid, chart, vector, lane)
                          for name, vector in zip(NUISANCE, (np.zeros_like(noise), noise, -noise), strict=True)}
                for arm in ARMS:
                    states = load_state(checkpoints, lock, seed, lane, arm)
                    key = f"{seed}:{lane}:{arm}"
                    rows = {}
                    for age in AGES if width == 33 else (512,):
                        for parameter, weight in zip(model.parameters(), states[age], strict=True):
                            parameter.copy_(weight)
                        observations = {}
                        for name, native in inputs.items():
                            field = model(*native, arm).reshape((width,)*3).numpy()
                            summary = threshold_summary(field, grid)
                            if width == 33 and age == 512 and name == "zero" and arm in ("shifted_odd", "cubic"):
                                summary["merges"] = {str(sign): anchor_merges(field, grid, sign) for sign in (1, -1)}
                            observations[name] = summary
                            if seed == SEEDS[0] and width == 33 and name == "zero":
                                # Store sampled scores for the viewer in units of the RMS of this field.
                                indices = [0, 4, 8, 12, 16, 20, 24, 28, 32]
                                subset = field[::2, ::2][:, :, indices].transpose(2, 1, 0)
                                scale = summary["rms"]
                                png_grid = np.clip(subset / max(scale, 1e-9), -2, 2)
                                atlas[f"{lane}:{arm}:{age}"] = {
                                    "scale": scale, "score": np.rint(40*png_grid).astype(np.int8).tolist(),
                                    "direction": model_direction(model, chart, native, arm), "topology": summary["thresholds"],
                                }
                        rows[age] = observations
                    measured["fits"][key] = rows
        result[width] = measured
    for path, payload in ((output, {"study": "kam-three-factor-query-topology-v1", "fit_lock_sha256":fit_sha,
                                   "ages": AGES, "thresholds": THRESHOLDS, "grids": result}),
                          (atlas_path, {"study": "kam-three-factor-query-geometric-atlas-v1", "seed": SEEDS[0],
                                        "ages": AGES, "atlas": atlas})):
        with path.open("xb") as handle:
            raw = serialize(payload)
            handle.write(raw)
        print(sha256(raw).hexdigest())


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("fit_sha")
    parser.add_argument("output", type=Path)
    parser.add_argument("atlas", type=Path)
    args = parser.parse_args()
    run(args.checkpoints, args.fit_sha, args.output, args.atlas)
