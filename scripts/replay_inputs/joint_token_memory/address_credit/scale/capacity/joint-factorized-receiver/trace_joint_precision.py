"""Isolate BF16 score rounding from shortlist changes with identical query and key features."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fit_address import read, sha, write
from prepare import WINDOW
from trace_joint_boundary import BANDS, WINDOWS
from train_joint_factor import ARMS, BATCH, SEEDS, STEPS, TARGETS, WIDTHS, inputs, origin


def compare(native, exact, mask, positions, k):
    x = native.masked_fill(~mask, -torch.inf)
    y = exact.masked_fill(~mask, -torch.inf)
    x_edge = x.topk(k+1, dim=-1).values
    y_edge = y.topk(k+1, dim=-1).values
    ranked = y.topk(k, dim=-1).indices
    native_ranked = positions-1
    torch.testing.assert_close(x.topk(k, dim=-1).indices, native_ranked, rtol=0, atol=0)
    overlap = (native_ranked[..., :, None] == ranked[..., None, :]).any(-1).sum(-1)
    return torch.stack((x_edge[..., -2] == x_edge[..., -1], y_edge[..., -2] == y_edge[..., -1],
                        overlap == k, overlap / k), -1)


@torch.inference_mode()
def run(parent, root, width, seed):
    device = torch.device("cuda")
    lock = root / "JOINT_TRAIN_SEAL.json"
    seal = read(lock)
    assert seal["protocol"] == sha(root / "JOINT_FACTOR_PROTOCOL.md")
    net, old_seal, old_weights = origin(parent, width, seed, device, training=True)
    old = read(old_seal)
    study = parent / "capacity_scale"
    tape, bank = study / "tape", study / "bank"
    assert old["tape"] == sha(tape / "receipt.json") and old["bank"] == sha(bank / "receipt.json")
    x, b, *_ = inputs(tape, bank, "validation", device)
    take = np.random.default_rng(970447).permutation(len(x))[:WINDOWS]
    x, b = x[take], b[take]
    current = torch.arange(WINDOW-TARGETS, WINDOW, device=device)[:, None]
    pos = torch.arange(1, WINDOW-1, device=device)[None, :]
    age = current-pos
    masks = ((age > 0) & (age <= 128), age > 128)
    slots = (slice(0,16),slice(16,24))
    grabbed = {}
    def hook(name):
        def observe(_, args, value):
            grabbed[name] = value
        return observe
    handles = [getattr(net.memory,k).register_forward_hook(hook(k)) for k in ("query","key")]
    output = {}
    for arm in ARMS:
        key = f"{width}-{seed}-{arm}"
        folder = root / "joint_train" / key
        file = folder / "receipt.json"
        assert seal["runs"][key]["receipt"] == sha(file)
        assert seal["runs"][key]["origin"] == sha(old_weights)
        fit = read(file)
        results = {}
        for step in (STEPS[0], STEPS[-1]):
            state = folder / f"step-{step}.pt"
            assert sha(state) == fit["checkpoints"][str(step)]["sha256"]
            net.load_state_dict(torch.load(state, weights_only=True, map_location="cpu")["decoder"])
            net.eval()
            counts = np.zeros((2,4),dtype=float)
            for i in range(0,len(x),BATCH):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, info = net(x[i:i+BATCH].long(), b[i:i+BATCH].long())
                    q = F.normalize(grabbed["query"].float(), dim=-1)
                    k = F.normalize(grabbed["key"].float(), dim=-1).transpose(1,2)
                    native = torch.bmm(q,k).float()
                wider_precision = torch.bmm(q,k)
                for j,(mask,band,slot) in enumerate(zip(masks,BANDS,slots,strict=True)):
                    c = compare(native,wider_precision,mask,info["location"][...,slot],band[1])
                    counts[j] += c.double().sum((0,1)).cpu().numpy()
            metrics = ("bf16_boundary_tie","fp32_boundary_tie","exact_bf16_fp32_agreement","slot_agreement")
            results[str(step)] = {band[0]:dict(zip(metrics,row/(len(x)*TARGETS),strict=True))
                                  for band,row in zip(BANDS,counts,strict=True)}
        output[arm] = results
    for h in handles:
        h.remove()
    return dict(width=width,seed=seed,seal=sha(lock),code=sha(Path(__file__)),
                windows=len(x),source="archival-validation",results=output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("width", type=int, choices=WIDTHS)
    p.add_argument("seed", type=int, choices=SEEDS)
    a = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    folder = a.root / "joint_precision"
    folder.mkdir(exist_ok=True)
    out = folder / f"{a.width}-{a.seed}.json"
    assert not out.exists()
    write(out, run(a.parent, a.root, a.width, a.seed))
