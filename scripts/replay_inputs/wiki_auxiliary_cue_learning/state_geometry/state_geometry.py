"""Measure cue displacement and exchange the complete front-end contribution."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from byte_model import ARCH, SEEDS, WIDTH, build
from cue_score import aggregate, tensor
from driver import token_losses
from fit_aux import wire_rows
from raw_base import amp, atomic_json

AGES = (256, 1024, 4096)
LAGS = (0, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80)
VIEWS = ("clean", "cue", "sham")
SWAPS = ("cue_raw", "cue_front", "sham_raw", "sham_front")
REGIONS = ("near", "later")
FRONTS = ("local6", "recurrent")
MODES = ("ordinary", "intact", "erased")


def run_capture(net, rows, k, device):
    front = net.token_embedding
    records = {}
    def get_raw(_mod, _args, output):
        records["raw"] = output
    def get_state(_mod, _args, output):
        records["state"] = output[0]
    handles = [front.base.register_forward_hook(get_raw)]
    if front.recurrent is not None:
        handles.append(front.recurrent.register_forward_hook(get_state))
    front.capture = True
    try:
        with amp(device):
            logits = net(rows[:, :-1])
        records["front"] = front.contribution
        records["loss"] = token_losses(logits[:, -k:], rows[:, -k:])
    finally:
        front.capture, front.contribution = False, None
        for handle in handles:
            handle.remove()
    return records


def intervene(net, rows, k, device, replacement):
    def inject(_mod, _args, found):
        assert found.shape == replacement.shape and found.dtype == replacement.dtype
        return replacement
    with net.token_embedding.register_forward_hook(inject), amp(device):
        logits = net(rows[:, :-1])
    return token_losses(logits[:, -k:], rows[:, -k:])


def displacement(a, b):
    a, b = a.float(), b.float()
    return torch.linalg.vector_norm(a - b, dim=-1) / torch.linalg.vector_norm(a, dim=-1).clamp_min(1e-9)


@torch.inference_mode()
def measure(net, wire, device):
    number = len(wire["lengths"])
    names = (*VIEWS, *SWAPS, *(f"{v}_{j}" for v in VIEWS[1:] for j in REGIONS))
    totals = {name: np.full(number, np.nan) for name in names}
    first = {name: np.full(number, np.nan) for name in names}
    vectors = ("raw", "front", "state") if net.token_embedding.recurrent is not None else ("raw", "front")
    trace = {v: {vec: np.full((number, len(LAGS) + 1), np.nan) for vec in vectors} for v in VIEWS[1:]}
    target_before_cue = 0
    for k in sorted(set(wire["lengths"].tolist())):
        subset = np.flatnonzero(wire["lengths"] == k)
        for offset in range(0, len(subset), 48):
            ids = subset[offset:offset + 48]
            rows = {name: tensor(wire[name][ids], device) for name in VIEWS}
            data = {v: run_capture(net, rows[v], k, device) for v in VIEWS}
            losses = {v: data[v]["loss"] for v in VIEWS}
            clean_raw, clean_front = (data["clean"][vec] for vec in ("raw", "front"))
            if not offset:
                for v in VIEWS:
                    replay = intervene(net, rows[v], k, device, data[v]["raw"] + data[v]["front"])
                    torch.testing.assert_close(replay, losses[v], rtol=0, atol=0)
            for v in VIEWS[1:]:
                raw, front = (data[v][vec] for vec in ("raw", "front"))
                changed = rows[v][:, :-1] != rows["clean"][:, :-1]
                first_at = changed.int().argmax(dim=-1)
                last_at = (WIDTH - 1) - changed.flip(-1).int().argmax(dim=-1)
                assert changed.any(dim=-1).all()
                assert torch.equal(rows[v][:, -k - 17:], rows["clean"][:, -k - 17:])
                losses[f"{v}_raw"] = intervene(net, rows[v], k, device, raw + clean_front)
                losses[f"{v}_front"] = intervene(net, rows[v], k, device, clean_raw + front)
                near = torch.arange(WIDTH, device=device)[None, :] <= last_at[:, None] + 8
                losses[f"{v}_near"] = intervene(net, rows[v], k, device, raw + torch.where(near[..., None], clean_front, front))
                losses[f"{v}_later"] = intervene(net, rows[v], k, device, raw + torch.where(near[..., None], front, clean_front))
                take = first_at[:, None] + torch.tensor(LAGS, device=device)
                valid = take < (WIDTH - k)
                target_before_cue += int((take[:, 0] >= WIDTH - k).sum())
                at = torch.cat((take.clamp_max(WIDTH - 1), torch.full_like(first_at[:, None], WIDTH - k)), dim=1)
                for vec in vectors:
                    changes = displacement(data["clean"][vec], data[v][vec])
                    selection = changes.gather(1, at)
                    selection[:, :-1] = selection[:, :-1].masked_fill(~valid, torch.nan)
                    trace[v][vec][ids] = selection.cpu().numpy()
            for name, values in losses.items():
                totals[name][ids] = values.double().sum(-1).cpu().numpy()
                first[name][ids] = values[:, 0].double().cpu().numpy()
    assert target_before_cue == 0
    assert all(np.isfinite(v).all() for v in (*totals.values(), *first.values()))
    geometry = {v: {vec: {"count": np.isfinite(x).sum(axis=0).tolist(), "sum_relative_l2": np.nansum(x, axis=0).tolist()}
                    for vec, x in rows.items()} for v, rows in trace.items()}
    return {"loss": aggregate(wire, totals, first), "geometry": geometry}


def load(rows, seed, front, mode, arm, age, fit, device):
    net = build(seed, arm, front).to(device).eval()
    path = rows / str(seed) / front / mode / f"{arm}-{age}.pt"
    ck = torch.load(path, weights_only=True, map_location="cpu")
    assert ck["stamp"] == (seed, front, mode, arm, age, fit["tape_sha256"], fit["ordinary_order"],
                           fit["auxiliary_source"], fit["auxiliary_order"])
    net.load_state_dict(ck["weights"])
    return net


def fixture(device):
    rng = np.random.default_rng(791263)
    clean = rng.integers(0, 256, (3, WIDTH + 1), dtype=np.uint8)
    cue = clean.copy()
    sham = clean.copy()
    cue[:, 20:26] ^= 1
    sham[:, 24:30] ^= 1
    sham[2, 24:30] ^= 1
    sham[2, 99:105] ^= 1
    wire = {"clean": clean, "cue": cue, "sham": sham, "groups": np.arange(3), "lengths": np.array([5, 6, 7])}
    for front in FRONTS:
        net = build(SEEDS[0], "dot", front).eval().to(device)
        with torch.no_grad():
            net.token_embedding.project.weight.normal_(0., .2)
        result = measure(net, wire, device)
        assert result["loss"]["targets"] == [5, 6, 7]
        if front == "local6":
            assert result["geometry"]["cue"]["front"]["sum_relative_l2"][-1] == 0
            loss = result["loss"]["sum_per_article"]
            np.testing.assert_array_equal(loss["cue"], loss["cue_later"])


def run(source, rows, seed, output, device):
    role = json.loads((source / "cue.safe.json").read_text())["roles"]["fresh"]
    wire = wire_rows(source / "fresh.npz", role["wire_sha256"])
    cells = {}
    for front in FRONTS:
        for mode in MODES:
            loc = rows / str(seed) / front / mode
            fit = json.loads((loc / "fit.safe.json").read_text())
            held = json.loads((loc / "held.safe.json").read_text())
            assert held["cue_roles"]["fresh"] == role
            for arm in ARCH:
                by_age = {}
                for age in AGES:
                    net = load(rows, seed, front, mode, arm, age, fit, device)
                    result = measure(net, wire, device)
                    baseline = held["arms"][arm][str(age)]["cue"]["fresh"]
                    assert result["loss"]["targets"] == baseline["targets"]
                    for v in VIEWS:
                        np.testing.assert_allclose(result["loss"]["sum_per_article"][v], baseline["sum_per_article"][v], rtol=0, atol=1e-8)
                    by_age[age] = result
                cells[f"{front}/{mode}/{arm}"] = by_age
    atomic_json(output, {"seed": seed, "role": role, "lags": LAGS, "cells": cells})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("fresh", type=Path)
    parser.add_argument("rows", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.device("cuda")
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        fixture(gpu)
        run(args.fresh, args.rows, args.seed, args.output, gpu)
