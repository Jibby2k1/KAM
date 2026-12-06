"""Paired frozen-feature fits with checkpoint selection by validation log loss."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from address_head import AddressHead, address_objective, geometry, target_read

SEEDS = (220517, 220531, 220549)
ARMS = ("dot-nll", "dot-correct", "dot-rotated",
        "product-nll", "product-correct", "product-rotated")
BATCH = 16
AGES = (0, 16, 32, 64, 128, 256, 512)
GATE = .1
AUX = .1


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, record):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    partial.replace(path)


def load(root, role, seed, device):
    path = root / f"{role}.npz"
    receipt = read(root / f"{role}.json")
    assert receipt["role"] == role and sha(path) == receipt["sha256"]
    with np.load(path, allow_pickle=False) as values:
        groups = set(values["groups"].tolist())
        assert len(groups) == receipt["groups"]
        assert values["short_lp"].size == receipt["targets"]
        columns = dict(tokens="tokens", query="query", key="key", body="short_lp",
                       lexical=f"lexical_{seed}", lex_hit="lex_hit", full="full_lp")
        tensors = {name: torch.as_tensor(values[column], device=device)
                   for name, column in columns.items()}
        tensors["tokens"] = tensors["tokens"].to(torch.int32)
    return tensors, groups, receipt


class FitInputs:
    def __init__(self, data):
        self.data = data
        query = data["query"]
        self.targets = query.shape[1]
        width = data["tokens"].shape[1]
        assert data["key"].shape == (len(query), width - 2, query.shape[-1])
        time = torch.arange(width - self.targets, width, device=query.device)[:, None]
        position = torch.arange(1, width - 1, device=query.device)[None]
        self.near, self.far = geometry(position[0], time[:, 0])
        self.causal = self.near | self.far
        far_len = time - 129
        assert int(far_len.min()) >= 8
        origin = torch.where(self.near, time - 128 + (position - time + 192) % 128,
                             1 + (position - 1 + far_len // 2) % far_len)
        self.rotated = origin - 1

    def measure(self, net, ids, labels):
        data = {k: v[ids] for k, v in self.data.items()}
        tokens = data["tokens"].long()
        truth = tokens[:, -self.targets:]
        candidate = tokens[:, None, 1:-1].expand(-1, self.targets, -1)
        gold = (candidate == truth[..., None]) & self.causal
        eligible = gold.any(-1) & ~data["lex_hit"]
        scores, selected, vote = net(data["query"].float(), data["key"].float(),
                                     self.near, self.far)
        shortlist = candidate.gather(-1, selected)
        body, lexical = data["body"].exp(), data["lexical"].exp()
        nll = -target_read(body, lexical, GATE, vote, shortlist, truth).clamp_min(1e-30).log()
        recovered = (shortlist == truth[..., None]).any(-1) & eligible
        if labels == "nll":
            aux = nll.new_zeros(())
        else:
            taught = gold
            if labels == "rotated":
                taught = gold.gather(-1, self.rotated.expand(len(tokens), -1, -1)) & self.causal
            aux = address_objective(scores, self.causal, taught, eligible)
        return nll, eligible, recovered, aux


@torch.no_grad()
def validate(net, dev):
    nll, eligible, recovered = 0., 0, 0
    n = len(dev.data["tokens"])
    for ids in torch.arange(n).split(BATCH):
        loss, available, hit, _ = dev.measure(net, ids, "nll")
        nll += float(loss.double().sum())
        eligible += int(available.sum())
        recovered += int(hit.sum())
    return dict(nll=nll / (n * dev.targets), eligible=eligible, recovered=recovered)


def train(root, arm, seed, device):
    holdout = root / "held_tape" / "receipt.json"
    hbank = root / "held_bank" / "receipt.json"
    held, bank = read(holdout), read(hbank)
    assert bank["tape"] == sha(holdout)
    assert {k: (v["groups"], v["targets"]) for k, v in held["roles"].items()} == {
        "web": (512, 65536), "policy": (8, 8192)}
    values, hosts, train_receipt = load(root / "features", "train", seed, device)
    dev_values, dev_hosts, dev_receipt = load(root / "features", "validation", seed, device)
    assert hosts.isdisjoint(dev_hosts)
    qualified = read(root / "QUALIFIED.json")
    for key in ("checkpoint", "tape", "bank"):
        assert train_receipt[key] == dev_receipt[key] == qualified[key]
    assert train_receipt["pca"] == dev_receipt["pca"] == qualified["basis"]
    assert sha(Path(__file__).with_name("address_head.py")) == qualified["head"]
    assert len(values["tokens"]) == 1024 and len(dev_values["tokens"]) == 384
    training, dev = FitInputs(values), FitInputs(dev_values)
    geometry_name, labels = arm.split("-")
    net = AddressHead(values["query"].shape[-1], nonlinear=geometry_name == "product").to(device)
    assert sum(t.numel() for t in net.parameters()) == 4608
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, betas=(.9, .95), weight_decay=.01)
    rng = np.random.default_rng(seed)
    schedule = np.concatenate([rng.permutation(len(values["tokens"])) for _ in range(8)])
    out = root / "fits" / f"{arm}-{seed}"
    out.mkdir(parents=True, exist_ok=False)
    trajectory, best = [], float("inf")
    for step in range(AGES[-1] + 1):
        if step:
            ids = torch.as_tensor(schedule[(step - 1) * BATCH:step * BATCH])
            losses, _, _, aux = training.measure(net, ids, labels)
            objective = losses.mean() + AUX * aux
            assert bool(torch.isfinite(objective))
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
        if step not in AGES:
            continue
        report = dict(step=step, **validate(net, dev))
        trajectory.append(report)
        # Retain all checkpoints for the prespecified geometry trajectories.
        path = out / f"step-{step}.pt"
        torch.save(net.state_dict(), path)
        report["sha256"] = sha(path)
        if report["nll"] < best:
            selected, best = step, report["nll"]
    write(out / "RECEIPT.json", dict(arm=arm, seed=seed, selection=selected, trajectory=trajectory,
          train=train_receipt["sha256"], validation=dev_receipt["sha256"], holdout=sha(holdout),
          held_bank=sha(hbank), protocol=sha(root / "FIT.md"), code=sha(Path(__file__))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("seed", choices=SEEDS, type=int)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    train(args.root, args.arm, args.seed, "cuda")
