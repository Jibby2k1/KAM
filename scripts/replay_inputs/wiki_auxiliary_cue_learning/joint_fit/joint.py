"""Train ordinary next-byte readers with a projected, prefix-only lexical gate."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from byte_model import AGES, ARCH, BATCH, SEEDS, WIDTH, build, initial_sha
from driver import clock, read_tape, token_losses
from fit_aux import wire_rows
from raw_base import amp, atomic_json, parameter_count

FRONT = "local6"
MODES = ("ordinary", "real", "rotated")
KEYS = ("p", "wrong", "cells")


def gate_loss(nll, cache, w):
    # The native model assigns positive mass. Use log1p to retain exact zero-weight identity.
    assert nll.dtype == cache.dtype == w.dtype == torch.float32
    ratio = torch.where(cache > 0, cache * torch.exp(nll.clamp(max=75)), cache)
    return nll - torch.log1p(w * (ratio - 1))


def fixture(device):
    nll = torch.tensor([[2., 4., 1.2], [.5, 1.25, 3.]], dtype=torch.float32, device=device)
    q = torch.tensor([[.8, .0, .15], [.0, .0, 1.]], dtype=torch.float32, device=device)
    w = torch.zeros_like(q, requires_grad=True)
    a = gate_loss(nll, q, w)
    assert torch.equal(a, nll)
    a.sum().backward()
    torch.testing.assert_close(w.grad, 1 - q * nll.exp())
    assert (w.grad < 0).any() and (w.grad > 0).any()
    high = torch.full_like(w, .75)
    b = gate_loss(nll, q, high)
    expected = -torch.log((1 - high) * nll.neg().exp() + high * q)
    torch.testing.assert_close(b, expected, atol=1e-6, rtol=1e-6)
    assert bool(((b - nll) <= -np.log(.25) + 1e-6).all())


def features(src, rows, tape):
    manifests = [json.loads((src / f"part-{k}.safe.json").read_text()) for k in range(4)]
    array = {k: [] for k in KEYS}
    for idx, pin in enumerate(manifests):
        lo, hi = 32768 * idx, 32768 * (idx + 1)
        assert pin["part"] == idx and pin["range"] == [lo, hi] and pin["tape_sha256"] == tape
        assert pin["bytes_sha256"] == sha256(rows[lo:hi].tobytes()).hexdigest()
        path = src / f"part-{idx}-private.npz"
        typed = wire_rows(path, pin["wire_sha256"])
        for name in KEYS:
            assert typed[name].shape == (32768, WIDTH)
            array[name].append(typed[name])
    return {k: np.concatenate(v) for k, v in array.items()}, [x["wire_sha256"] for x in manifests]


def fit(tape, src, dev_dir, root, seed, arm, device):
    fixture(device)
    parts, tape_pin = read_tape(tape, ("train",), smoke=False)
    rows = parts["train"][0]
    prefix, source_hashes = features(src, rows, tape_pin)
    order = np.random.default_rng(seed).permutation(len(rows))
    order_pin = sha256(order.astype("<u4").tobytes()).hexdigest()
    x = torch.from_numpy(rows[order]).to(device)
    arrays = {k: torch.from_numpy(v[order]).to(device) for k, v in prefix.items()}
    dpin = json.loads((dev_dir / "panels.safe.json").read_text())
    assert dpin["tape_sha256"] == tape_pin
    val = wire_rows(dev_dir / "validation-private.npz", dpin["sources"]["validation"]["sha256"])
    keep = np.random.default_rng(684505).permutation(len(val["rows"]))[:768]
    val = {k: v[keep] for k, v in val.items() if k in ("rows", "p", "control", "cells")}
    place = root / str(seed) / arm
    place.mkdir(parents=True, exist_ok=False)
    results = {}
    for mode in MODES:
        net = build(seed, arm, FRONT).to(device)
        gate = torch.nn.Parameter(torch.zeros(25, dtype=torch.float32, device=device))
        optimizer = torch.optim.AdamW([{"params": net.parameters()},
                                       {"params": [gate], "lr": .001, "weight_decay": 0.}],
                                      lr=.001, weight_decay=.01, fused=True)
        ck0 = initial_sha(net)
        best = {}
        elapsed = 0.
        largest_loss = torch.zeros((), device=device)
        last = clock(device)
        for step in range(AGES[-1] + 1):
            if step in AGES:
                elapsed += clock(device) - last
                wt = gate.detach().clone()
                if mode == "ordinary":
                    assert torch.count_nonzero(wt) == 0
                nll, counts = replay(net, val, wt.cpu().numpy(), np.asarray(dpin["count_weights"]), device, mode)
                best[step] = {"validation_nll": {k: float(sum(v) / counts.sum()) for k, v in nll.items()},
                              "optimizer_seconds": elapsed, "gates": wt.cpu().tolist()}
                path = place / f"{mode}-{step}.pt"
                pending = path.with_suffix(".pending")
                torch.save({"weights": net.state_dict(), "gate": wt.cpu(),
                            "pin": (seed, arm, mode, step, tape_pin, order_pin, source_hashes)}, pending)
                pending.replace(path)
                last = clock(device)
            if step == AGES[-1]:
                break
            net.train()
            section = slice(step * BATCH, (step + 1) * BATCH)
            xn = x[section].long()
            cells = arrays["cells"][section].long()
            optimizer.zero_grad(set_to_none=True)
            with amp(device):
                logits = net(xn[:, :-1])
            nll = token_losses(logits, xn[:, 1:])
            largest_loss = torch.maximum(largest_loss, nll.detach().max())
            q = arrays["wrong" if mode == "rotated" else "p"][section]
            projected = gate[cells] * (cells > 0) * (0. if mode == "ordinary" else 1.)
            loss = gate_loss(nll, q, projected).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(net.parameters()) + [gate], 1.0)
            optimizer.step()
            with torch.no_grad():
                gate.clamp_(0., .75)
        assert torch.isfinite(loss) and largest_loss.item() < 75
        results[mode] = {"initial_sha256": ck0, "parameters": parameter_count(net) + gate.numel(), "ages": best}
        print(seed, arm, mode, best[AGES[-1]]["validation_nll"], flush=True)
    assert len({r["initial_sha256"] for r in results.values()}) == 1
    atomic_json(place / "fit.safe.json", {"cells": results, "tape_sha256": tape_pin, "order": order_pin,
                                          "features": source_hashes, "ordinary_targets": len(rows) * WIDTH})


@torch.inference_mode()
def replay(net, wire, learned, count, device, mode, slices=False):
    net.eval()
    x = torch.from_numpy(wire["rows"]).to(device)
    a = torch.from_numpy(wire["p"].astype(np.float32, copy=False)).to(device)
    control_key = "wrong" if "wrong" in wire else "control"
    b = torch.from_numpy(wire[control_key].astype(np.float32, copy=False)).to(device)
    f = torch.from_numpy(wire["cells"]).to(device).long()
    trained = torch.as_tensor(learned, dtype=torch.float32, device=device)
    transfer = torch.as_tensor(count, dtype=torch.float32, device=device)
    names = ("native", "correct", "rotated", "count_gate")
    collected = {k: [] for k in names}
    for lo in range(0, len(x), BATCH):
        ix = slice(lo, lo + BATCH)
        r = x[ix].long()
        with amp(device):
            logits = net(r[:, :-1])
        nll = token_losses(logits, r[:, 1:])
        assert bool((nll < 75).all())
        w, q, rot = trained[f[ix]] * (f[ix] > 0), a[ix], b[ix]
        values = (nll, gate_loss(nll, q, w), gate_loss(nll, rot, w), gate_loss(nll, q, transfer[f[ix]]))
        for name, l in zip(names, values, strict=True):
            collected[name].append(l.double().cpu().numpy())
    cols = {k: np.concatenate(v) for k, v in collected.items()}
    if mode == "ordinary":
        assert np.array_equal(cols["native"], cols["correct"]) and np.array_equal(cols["native"], cols["rotated"])
    assert all(np.isfinite(w).all() for w in cols.values())
    if not slices:
        return {k: g.sum(1) for k, g in cols.items()}, np.full(len(x), WIDTH, dtype=np.int32)
    _, g = np.unique(wire["groups"], return_inverse=True)
    idx = np.broadcast_to(g[:, None], wire["cells"].shape)
    s = {"all": np.ones_like(wire["cells"], bool), "supported": wire["p"] > 0,
         "unsupported": (wire["cells"] > 0) & (wire["p"] == 0), "other": ~wire["alpha"]}
    return {k: {"counts": np.bincount(idx[m], minlength=len(np.unique(g))).tolist(),
                "sums": {n: np.bincount(idx[m], weights=v[m], minlength=len(np.unique(g))).tolist()
                         for n, v in cols.items()}} for k, m in s.items()}


def held(src, dev_dir, root, seed, arm, device):
    fixture(device)
    pin = json.loads((src / "confirm.safe.json").read_text())
    assert pin["article_components"] == 128 and pin["shape"] == [2048, 128] and pin["excluded_ordinary_components"] >= 128
    panels = json.loads((dev_dir / "panels.safe.json").read_text())
    parts = {"confirm": wire_rows(src / "confirm-private.npz", pin["wire_sha256"]),
             "publisher": wire_rows(dev_dir / "test-private.npz", panels["sources"]["test"]["sha256"])}
    p = root / str(seed) / arm
    fit_pin = json.loads((p / "fit.safe.json").read_text())
    assert fit_pin["tape_sha256"] == pin["tape_sha256"] == panels["tape_sha256"]
    assert fit_pin["ordinary_targets"] == 16777216
    results = {}
    for mode in MODES:
        timeline = {}
        for z in AGES:
            net = build(seed, arm, FRONT).eval().to(device)
            ck = torch.load(p / f"{mode}-{z}.pt", weights_only=True, map_location="cpu")
            assert ck["pin"] == (seed, arm, mode, z, fit_pin["tape_sha256"], fit_pin["order"], fit_pin["features"])
            net.load_state_dict(ck["weights"])
            w = ck["gate"].numpy()
            assert w.tolist() == fit_pin["cells"][mode]["ages"][str(z)]["gates"]
            if z == 0:
                assert np.count_nonzero(w) == 0
            timeline[z] = {r: replay(net, rows, w, np.asarray(panels["count_weights"]), device, mode, slices=True)
                           for r, rows in parts.items()}
        results[mode] = timeline
    for m in ("real", "rotated"):
        assert results["ordinary"][0] == results[m][0]
    atomic_json(p / "held.safe.json", {"sources": {"confirm": pin["wire_sha256"], "publisher": panels["sources"]["test"]["sha256"]},
                                      "cells": results})


if __name__ == "__main__":
    pa = ArgumentParser(description=__doc__)
    pa.add_argument("mode", choices=("fixture", "fit", "held"))
    for name in ("tape", "source", "dev", "out"):
        pa.add_argument(name, type=Path)
    pa.add_argument("seed", type=int, choices=SEEDS)
    pa.add_argument("arm", choices=ARCH)
    args = pa.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.device("cuda")
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        if args.mode == "fixture":
            fixture(gpu)
        elif args.mode == "fit":
            fit(args.tape, args.source, args.dev, args.out, args.seed, args.arm, gpu)
        else:
            held(args.source, args.dev, args.out, args.seed, args.arm, gpu)
