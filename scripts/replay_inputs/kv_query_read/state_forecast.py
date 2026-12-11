"""A bounded forecast update with paired recurrent controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ARMS = ("mean", "decay", "gru", "signed")
SEEDS = (31, 47, 73)
AGES = (0, 1, 4, 12)
WIDTH = 32


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(base, factor, role):
    path = factor / f"FACTOR_{role}.npz"
    with np.load(base / f"INPUT_{role}.npz", allow_pickle=False) as inputs, \
            np.load(path, allow_pickle=False) as archive:
        assert inputs["factor_sha256"] == sha(path)
        assert inputs["checkpoint_sha256"] == archive["checkpoint_sha256"]
        prefix, candidate, hit = (torch.from_numpy(inputs[key])
                                  for key in ("prefix", "candidate", "observed"))
        weights = torch.from_numpy(archive["probs"])[..., :2].float()
        features = torch.from_numpy(archive["token_features"])[..., 1].float()
        assert prefix.shape == (len(weights), 64, WIDTH)
        assert candidate.shape[:-1] == hit.shape == weights.shape[:-1]
        assert (hit.sum(-1) <= 1).all()
        assert np.array_equal(hit.any(-1).numpy(), archive["available"])
        return prefix, candidate, hit, weights, features, archive["host"]


class Forecast(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.read = nn.Linear(WIDTH, WIDTH, bias=False)
        self.gain = nn.Linear(2, 1)
        nn.init.normal_(self.read.weight, std=.001)
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)
        if arm in ("gru", "signed"):
            self.gates = nn.Linear(2 * WIDTH, 2 * WIDTH)
            self.proposal = nn.Linear(2 * WIDTH, WIDTH)

    def encode(self, prefix):
        h = prefix.new_zeros((len(prefix), WIDTH))
        if self.arm == "mean":
            return prefix.mean(1)
        if self.arm == "decay":
            for x in prefix.unbind(1):
                h = h.lerp(x, .0625)
            return h
        # Factor the input affine once. Both arms still update the state
        # in the same 64-step causal order.
        gx = nn.functional.linear(prefix, self.gates.weight[:, :WIDTH], self.gates.bias)
        cx = nn.functional.linear(prefix, self.proposal.weight[:, :WIDTH], self.proposal.bias)
        for g, c in zip(gx.unbind(1), cx.unbind(1), strict=True):
            keep, reset = (g + nn.functional.linear(h, self.gates.weight[:, WIDTH:])).chunk(2, -1)
            if self.arm == "gru":
                value = (c + nn.functional.linear(reset.sigmoid() * h,
                                                   self.proposal.weight[:, WIDTH:])).tanh()
            else:
                value = (c + nn.functional.linear(h, self.proposal.weight[:, WIDTH:])).tanh()
                value = value * reset.tanh()
            h = h.lerp(value, keep.sigmoid())
        return h

    def forward(self, prefix, candidate, short, related):
        state = self.encode(prefix)
        score = torch.einsum("bqkd,bd->bqk", candidate, self.read(state)) / WIDTH**.5
        gain = 2 * self.gain(torch.stack((short.clamp_min(1e-20).log() / 10, related), -1))
        return (short.clamp_min(1e-20).log() + score * gain.sigmoid().squeeze(-1)).log_softmax(-1)


def conditional(weights):
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)


def predict(model, data, device, intervention="native"):
    prefix, candidate, _, weights, related, _ = data
    if intervention == "reset16":
        prefix = prefix[:, -16:]
    if intervention == "shuffle":
        generator = torch.Generator().manual_seed(9741)
        order = torch.rand(prefix.shape[:2], generator=generator).argsort(dim=-1)
        prefix = prefix.gather(1, order[..., None].expand_as(prefix))
    if intervention == "zero":
        prefix = torch.zeros_like(prefix)
    with torch.inference_mode():
        return torch.cat([model(prefix[i:i+16].to(device).float(),
                                candidate[i:i+16].to(device).float(),
                                weights[i:i+16, ..., 0].to(device),
                                related[i:i+16].to(device)).cpu()
                          for i in range(0, len(prefix), 16)])


def kl(logp, weights):
    q = conditional(weights)
    return (q * (q.clamp_min(1e-20).log() - logp)).sum(-1)


def train(args):
    base, factor, device = args.base, args.factor, args.device
    data = load(base, factor, "train")
    dev = load(base, factor, "calibration")
    prefix, candidate, _, weights, related, hosts = data
    assert not set(hosts) & set(dev[-1])
    torch.manual_seed(args.seed)
    model = Forecast(args.arm).to(device)
    initial = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    rng = np.random.default_rng(args.seed)
    trace = []
    best = None
    for age in range(AGES[-1] + 1):
        if age:
            for _ in range(32):
                i = rng.integers(len(prefix), size=16)
                j = rng.integers(weights.shape[1], size=(len(i), 16))
                c = candidate[i[:, None], j].to(device).float()
                w = weights[i[:, None], j].to(device)
                r = related[i[:, None], j].to(device)
                logp = model(prefix[i].to(device).float(), c, w[..., 0], r)
                loss = kl(logp, w[..., 1]).mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optim.step()
        if age in AGES:
            score = float(kl(predict(model, dev, device), dev[3][..., 1]).mean())
            assert np.isfinite(score)
            trace.append({"age": age, "conditional_kl": score})
            if best is None or score < best[0]:
                best = score, age, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    report = {"arm": args.arm, "seed": args.seed, "age": best[1], "trace": trace,
              "parameters": sum(p.numel() for p in model.parameters()),
              "train_groups": len(set(hosts)), "calibration_groups": len(set(dev[-1])),
              "train_sha256": sha(base / "INPUT_train.npz"),
              "calibration_sha256": sha(base / "INPUT_calibration.npz")}
    torch.save({"state": best[2], "initial": initial, "metadata": report},
               base / f"FIT_{args.arm}_{args.seed}.pt")
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--factor", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", default="cuda")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    train(parser.parse_args())
