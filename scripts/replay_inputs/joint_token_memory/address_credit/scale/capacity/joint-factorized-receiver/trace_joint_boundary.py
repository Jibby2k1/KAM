"""Trace the full score-space geometry of shortlist changes on archived text."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fit_address import read, sha, write
from prepare import WINDOW
from train_joint_factor import ARMS, BATCH, SEEDS, STEPS, TARGETS, WIDTHS, inputs, origin

WINDOWS = 64
BANDS = (("near", 16), ("far", 8))


def compare(base, score, mask, k):
    initial = base.masked_fill(~mask, -torch.inf)
    current = score.masked_fill(~mask, -torch.inf)
    old = initial.topk(k, dim=-1)
    new = current.topk(k, dim=-1)
    initial_gap = old.values[..., -1] - initial.topk(k+1, dim=-1).values[..., -1]
    drift = score - base
    span = drift.masked_fill(~mask, -torch.inf).amax(-1) - drift.masked_fill(~mask, torch.inf).amin(-1)
    common = (old.indices[..., :, None] == new.indices[..., None, :]).any(-1).sum(-1)
    certified = initial_gap > span + 2e-6
    assert not bool((certified & (common != k)).any())
    return new.indices, initial_gap, span, common, certified


def sample(net, x, b):
    values = {}
    def capture(name):
        def hook(module, args, result):
            values[name] = result
        return hook
    handles = [getattr(net.memory, name).register_forward_hook(capture(name))
               for name in ("query", "key")]
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, info = net(x, b)
            dot = torch.bmm(F.normalize(values["query"].float(), dim=-1),
                            F.normalize(values["key"].float(), dim=-1).transpose(1, 2)).float()
        return dot, info["location"], info["old"], info["valid"]
    finally:
        for h in handles:
            h.remove()


def quantiles(x):
    return np.quantile(x, [.10, .50, .90]).tolist()


@torch.inference_mode()
def run(parent, root, width, seed):
    device = torch.device("cuda")
    seal_path = root / "JOINT_TRAIN_SEAL.json"
    joint = read(seal_path)
    assert joint["protocol"] == sha(root / "JOINT_FACTOR_PROTOCOL.md")
    net, old_seal, origin_path = origin(parent, width, seed, device, training=True)
    store = parent / "capacity_scale"
    x, b, *_ = inputs(store / "tape", store / "bank", "validation", device)
    old = read(old_seal)
    assert old["tape"] == sha(store / "tape" / "receipt.json")
    assert old["bank"] == sha(store / "bank" / "receipt.json")
    take = np.random.default_rng(970447).permutation(len(x))[:WINDOWS]
    x, b = x[take], b[take]
    current = torch.arange(WINDOW-TARGETS, WINDOW, device=device)[:, None]
    pos = torch.arange(1, WINDOW-1, device=device)[None, :]
    age = current-pos
    masks = ((age > 0) & (age <= 128), age > 128)
    assert all(bool((mask.sum(-1) > k).all()) for mask, (_, k) in zip(masks, BANDS))
    arms = {}
    for arm in ARMS:
        key = f"{width}-{seed}-{arm}"
        folder = root / "joint_train" / key
        receipt = folder / "receipt.json"
        assert joint["runs"][key]["origin"] == sha(origin_path)
        assert joint["runs"][key]["receipt"] == sha(receipt)
        training = read(receipt)
        baseline = []
        rows = {}
        for step in STEPS:
            checkpoint = folder / f"step-{step}.pt"
            assert training["checkpoints"][str(step)]["sha256"] == sha(checkpoint)
            net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["decoder"])
            net.eval()
            band_stats = {name: [] for name, _ in BANDS}
            for batch_idx, i in enumerate(range(0, len(x), BATCH)):
                text, bank = x[i:i+BATCH].long(), b[i:i+BATCH].long()
                scores, loc, lexical, valid = sample(net, text, bank)
                if step == 0:
                    baseline.append(scores)
                y = text[:, -TARGETS:]
                same_id = text[:, None, 1:-1] == y[..., None]
                uncovered = ~((lexical == y[..., None]) & valid).any(-1)
                k_start = 0
                for mask, (name, k) in zip(masks, BANDS):
                    top, gap, span, overlap, certified = compare(baseline[batch_idx], scores, mask, k)
                    torch.testing.assert_close(top+1, loc[..., k_start:k_start+k], rtol=0, atol=0)
                    k_start += k
                    has_support = uncovered & (same_id & mask).any(-1)
                    recovered = same_id.gather(-1, top).any(-1)
                    band_stats[name].append(torch.stack((gap, span, overlap, certified,
                                                         has_support, has_support & recovered), -1)
                                            .flatten(0, 1).cpu().numpy())
            bands = {}
            for name, k in BANDS:
                a = np.concatenate(band_stats[name], axis=0)
                bands[name] = dict(targets=len(a), initial_boundary_gap=quantiles(a[:, 0]),
                                   score_drift_range=quantiles(a[:, 1]), certified=float(a[:, 3].mean()),
                                   exact_retention=float((a[:, 2] == k).mean()),
                                   mean_slot_overlap=float(a[:, 2].mean()/k),
                                   eligible=int(a[:, 4].sum()), recovered=int(a[:, 5].sum()))
            rows[str(step)] = bands
        arms[arm] = rows
    return dict(width=width, seed=seed, windows=WINDOWS, source="archival-validation",
                seal=sha(seal_path), code=sha(Path(__file__)), results=arms)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("width", type=int, choices=WIDTHS)
    p.add_argument("seed", type=int, choices=SEEDS)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    directory = args.root / "joint_boundary"
    directory.mkdir(exist_ok=True)
    dest = directory / f"{args.width}-{args.seed}.json"
    assert not dest.exists()
    write(dest, run(args.parent, args.root, args.width, args.seed))
