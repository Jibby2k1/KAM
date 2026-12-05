"""Find the context length each frozen checkpoint needs for its observed loss."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import torch
from torch.nn import functional as F

HORIZONS = (1, 2, 4, 8, 16, 32, 64)
STEPS = (32, 128, 512, 1024)
COMMON = slice(64, 128)
GROUPS = 16


def suffix_logits(model, tokens, positions):
    if hasattr(model, "recurrent"):
        return model(tokens)
    # Preserve absolute positions and keep every within-window causal layer.
    h = model.token_embedding(tokens) + model.position(positions)
    width = tokens.shape[1]
    mask = torch.ones((width, width), dtype=torch.bool, device=tokens.device).triu(1)
    for i, block in enumerate(model.blocks):
        h = block(h, mask)
        if model.memory_layers:
            h = h + model.memory_layers[i](h)
    return model.lm_head(model.final_norm(h))


@torch.inference_mode()
def measure(net, raw, device):
    y = raw[:, 1:]
    x = raw[:, :-1]
    ends = torch.arange(x.shape[1], device=device)[COMMON]
    total = {"full_all": 0., "full_common": 0., **{str(k): 0. for k in HORIZONS}}
    has_bank = bool(getattr(net, "memory_layers", []))
    if has_bank:
        total["gate_off_common"] = 0.
    for at in range(0, len(x), GROUPS):
        xi = torch.as_tensor(x[at:at+GROUPS].copy(), device=device, dtype=torch.long)
        yi = torch.as_tensor(y[at:at+GROUPS].copy(), device=device, dtype=torch.long)
        original = net(xi)
        if not at:
            full_positions = torch.arange(x.shape[1], device=device)
            torch.testing.assert_close(original, suffix_logits(net, xi, full_positions),
                                       rtol=1e-5, atol=3e-6)
        lp = F.cross_entropy(original.transpose(1, 2), yi, reduction="none").double()
        total["full_all"] += lp.sum().item()
        total["full_common"] += lp[:, COMMON].sum().item()
        targets = yi[:, COMMON].reshape(-1)
        for k in HORIZONS:
            region = xi.unfold(1, k, 1)[:, ends-k+1, :]
            positions = ends[:, None] - torch.arange(k-1, -1, -1, device=device)[None, :]
            tokens = region.reshape(-1, k)
            sites = positions.expand(region.shape).reshape_as(tokens)
            last = suffix_logits(net, tokens, sites)[:, -1]
            total[str(k)] += F.cross_entropy(last, targets, reduction="none").double().sum().item()
        if has_bank:
            gates = [layer.gate.logit for layer in net.memory_layers]
            prior = [gate.clone() for gate in gates]
            try:
                for gate in gates:
                    gate.zero_()
                alt = net(xi)[:, COMMON].reshape(-1, original.shape[-1])
                total["gate_off_common"] += F.cross_entropy(
                    alt, targets, reduction="none").double().sum().item()
            finally:
                for gate, old in zip(gates, prior, strict=True):
                    gate.copy_(old)
    return {mode: val / (len(raw) * (x.shape[1] if mode == "full_all" else len(ends)))
            for mode, val in total.items()}


def fixture(model, seed):
    torch.manual_seed(seed)
    queried, prefix, alternate = torch.randint(256, (3, 32))
    suffix = queried[-8:]
    rows = torch.stack((torch.cat((prefix[:-8], suffix)), torch.cat((alternate[:-8], suffix))))
    for name in ("dot", "gru", "kam_identity", "kam_silu"):
        net = model(name, seed).eval()
        local_logits = suffix_logits(net, rows[:, -8:], torch.arange(24, 32))
        torch.testing.assert_close(local_logits[0], local_logits[1], rtol=0, atol=0)
        torch.testing.assert_close(net(rows), suffix_logits(net, rows, torch.arange(32)),
                                   rtol=0, atol=0)


def main(corpus, history, output, seed):
    sys.path.insert(0, str(history))
    from run import ARMS, atomic_json, model, raw_source, windows
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fixture(model, seed)
    device = torch.device("cuda")
    path = history / "rows" / str(seed)
    fit = json.loads((path / "fit.safe.json").read_text())
    ref = json.loads((path / "test.safe.json").read_text())
    valid, val_id = windows(raw_source(corpus, "validation"), "validation", 741042, 512)
    test, test_id = windows(raw_source(corpus, "test"), "test", 741043, 1024)
    assert (val_id, test_id) == (fit["validation_sha256"], ref["test_sha256"])
    out = {}
    for arm in ARMS:
        net = model(arm, seed).to(device).eval()
        trajectory = {}
        for age in STEPS:
            check = torch.load(path / f"{arm}-{age}.pt", map_location="cpu", weights_only=True)
            assert (check["step"], check["seed"], check["arm"], check["train_sha256"]) == (
                age, seed, arm, fit["train_sha256"])
            net.load_state_dict(check["weights"])
            trajectory[age] = measure(net, valid[:256], device)
        held = measure(net, test, device)
        assert abs(held["full_all"] - ref["arms"][arm]["nll"]) < 1e-5
        out[arm] = {"trajectory": trajectory, "held": held}
    atomic_json(output, {"test_sha256": test_id, "validation_sha256": val_id,
                         "validation_stories": 256, "test_stories": 1024, "arms": out})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("history", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int)
    a = p.parse_args()
    main(a.corpus, a.history, a.out, a.seed)
