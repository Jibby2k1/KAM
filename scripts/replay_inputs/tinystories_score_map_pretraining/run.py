"""Run fixed-exposure, story-bounded byte pretraining and held interventions."""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from kam.memory import SparseMemoryConfig, SparseSeparableMemory
from kam.transformer.config import TransformerConfig
from kam.transformer.decoder import ModernDecoder
from kam.transformer.layers import RMSNorm
from source_audit import FILES, MARK

ARMS = ("dot", "kam_identity", "kam_silu", "gru")
SEEDS = (741211, 741223, 741239)
WIDTH, BATCH, VOCAB = 128, 32, 256
AGES = (0, 32, 128, 512, 1024)
CFG = TransformerConfig(d_model=32, n_heads=4, n_layers=2, d_ff=64,
                        vocab_size=VOCAB, max_seq_len=WIDTH)
OFFSETS = (15, 31, 47, 63, 79, 95, 111, 127)


def shaped(x):
    direction = F.silu(x)
    return direction * (x.norm(dim=-1, keepdim=True) /
                        direction.norm(dim=-1, keepdim=True).clamp_min(1e-12))


class SiLUScoreMemory(SparseSeparableMemory):
    def route(self, query, *, return_diagnostics=True):
        if return_diagnostics:
            raise ValueError("This experiment records activation geometry without route diagnostics")
        flat = query.reshape(-1, query.shape[-1])
        return self.router(shaped(flat), shaped(self.keys))


class GRUDecoder(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, CFG.d_model)
        self.recurrent = nn.GRU(CFG.d_model, hidden, batch_first=True)
        self.norm = RMSNorm(hidden, CFG.norm_eps)
        self.lm_head = nn.Linear(hidden, VOCAB, bias=False)

    def forward(self, x):
        hidden, _ = self.recurrent(self.embed(x))
        return self.lm_head(self.norm(hidden))


def parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def bank(seed, nonlinear):
    torch.manual_seed(seed)
    cls = SiLUScoreMemory if nonlinear else SparseSeparableMemory
    decoder = ModernDecoder(CFG)
    for layer in range(CFG.n_layers):
        decoder.memory_layers.append(cls(SparseMemoryConfig(
            d_model=CFG.d_model, num_supports=16, top_k=4), seed=seed + layer))
    return decoder


def model(arm, seed):
    identity = bank(seed, False)
    target = parameters(identity)
    if arm == "kam_identity":
        return identity
    if arm == "kam_silu":
        nonlinear = bank(seed, True)
        assert all(torch.equal(value, nonlinear.state_dict()[name])
                   for name, value in identity.state_dict().items())
        return nonlinear
    torch.manual_seed(seed)
    if arm == "dot":
        result = ModernDecoder(replace(CFG, d_ff=75))
        shared = {name: value for name, value in identity.state_dict().items()
                  if name in result.state_dict() and value.shape == result.state_dict()[name].shape}
        result.load_state_dict(shared, strict=False)
    else:
        result = GRUDecoder(64)
    if abs(parameters(result) / target - 1) > .01:
        raise ValueError((arm, parameters(result), target))
    return result


def raw_source(root, split):
    name, size, digest = FILES[split]
    raw = (root / name).read_bytes()
    if len(raw) != size or sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unregistered {split} source")
    return raw


def story_bounds(raw):
    starts, counts = [], []
    left = raw.find(MARK)
    if left < 0:
        raise ValueError("No document markers")
    left += len(MARK)
    right = raw.find(MARK, left)
    while right >= 0:
        count = right - left - WIDTH
        if count > 0:
            starts.append(left)
            counts.append(count)
        left = right + len(MARK)
        right = raw.find(MARK, left)
    return np.array(starts, dtype=np.int64), np.array(counts, dtype=np.int64)


def windows(raw, split, seed, size):
    starts, counts = story_bounds(raw)
    rng = np.random.Generator(np.random.PCG64(seed))
    if split == "train":
        cumulative = counts.cumsum()
        sample = rng.integers(cumulative[-1], size=size)
        stories = np.searchsorted(cumulative, sample, side="right")
        pos = starts[stories] + sample - (cumulative[stories] - counts[stories])
    else:
        stories = rng.choice(len(counts), size=size, replace=False)
        pos = starts[stories] + rng.integers(counts[stories])
    array = np.frombuffer(raw, dtype=np.uint8)[pos[:, None] + np.arange(WIDTH + 1)]
    return array, sha256(array.tobytes()).hexdigest()


def atomic_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    pending.replace(path)


def atomic_torch(path, value):
    pending = path.with_suffix(".pending")
    torch.save(value, pending)
    pending.replace(path)


def batch(item, device):
    data = torch.as_tensor(item, device=device).long()
    return data[:, :-1], data[:, 1:]


def token_nll(logits, y):
    return F.cross_entropy(logits.transpose(1, 2), y, reduction="none")


@torch.inference_mode()
def validate(net, rows, device):
    hidden, total = [], []
    norm = net.norm if isinstance(net, GRUDecoder) else net.final_norm
    def capture(_module, _inputs, value):
        hidden.append(value.cpu())
    handle = norm.register_forward_hook(capture)
    net.eval()
    try:
        for i in range(0, len(rows), BATCH):
            x, y = batch(rows[i:i+BATCH], device)
            total.append(token_nll(net(x), y).cpu())
    finally:
        handle.remove()
    all_hidden = torch.cat(hidden)
    sampled = all_hidden[:, OFFSETS].reshape(-1, all_hidden.shape[-1])
    trajectory = all_hidden[:8]
    return torch.cat(total).double().mean().item(), sampled, trajectory


def covariance_summary(states):
    z = states.double()
    z = z - z.mean(0)
    covariance = z.T @ z
    dimensions = covariance.trace().square() / covariance.square().sum()
    return z, float(dimensions)


def cka(x, y):
    scale = (x.T @ x).norm() * (y.T @ y).norm()
    return float((x.T @ y).square().sum() / scale)


def fit(root, output, seed, device, smoke):
    ages = (0, 1, 3) if smoke else AGES
    training, data_hash = windows(raw_source(root, "train"), "train", seed + 830000, ages[-1]*BATCH)
    valid, valid_hash = windows(raw_source(root, "validation"), "validation", 741042, 32 if smoke else 512)
    out = output / str(seed)
    out.mkdir(exist_ok=False, parents=True)
    receipt = {"train_sha256": data_hash, "validation_sha256": valid_hash,
               "targets_per_fit": len(training)*WIDTH, "arms": {}}
    for arm in ARMS:
        net = model(arm, seed).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
        elapsed, metrics, observed = 0., {}, []
        for step in range(ages[-1]+1):
            if step in ages:
                loss, states, trajectories = validate(net, valid, device)
                z, dims = covariance_summary(states)
                observed.append(z)
                metrics[step] = {"nll": loss, "participation_ratio": dims}
                atomic_torch(out / f"{arm}-{step}.pt",
                             {"weights": net.state_dict(), "opt": opt.state_dict(),
                              "step": step, "seed": seed, "arm": arm, "train_sha256": data_hash,
                              "validation_states": states, "validation_trajectories": trajectories})
            if step == ages[-1]:
                break
            net.train()
            x, y = batch(training[step*BATCH:(step+1)*BATCH], device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x).flatten(0,1), y.flatten())
            loss.backward()
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed += perf_counter() - start
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss in {arm}, step {step}")
        for step, z in zip(ages, observed, strict=True):
            metrics[step]["cka_to_final"] = cka(z, observed[-1])
        receipt["arms"][arm] = {"trainable_parameters": parameters(net),
                                "training_seconds": elapsed, "validation": metrics}
        print(seed, arm, receipt["arms"][arm], flush=True)
    atomic_json(out / "fit.safe.json", receipt)


@torch.inference_mode()
def intervention(net, rows, device):
    net.eval()
    cut = 64
    if np.any(np.all(rows[:, :cut] == np.roll(rows[:, :cut], 1, 0), axis=1)):
        raise ValueError("A donor has an identical prefix")
    perturbed = np.concatenate((np.roll(rows[:, :cut], 1, 0), rows[:, cut:]), axis=1)
    clean, swap, kl, disabled = [], [], [], []
    gates = [layer.gate.logit for layer in getattr(net, "memory_layers", [])]
    for i in range(0, len(rows), BATCH):
        x, y = batch(rows[i:i+BATCH], device)
        mixed, _ = batch(perturbed[i:i+BATCH], device)
        logits = net(x)
        if i == 0 and not torch.equal(logits, net(torch.cat((x[:, :cut], x[:, cut:]), dim=1))):
            raise ValueError("Identity splice changed logits")
        alternate = net(mixed)
        clean.append(token_nll(logits, y).cpu())
        swap.append(token_nll(alternate, y).cpu())
        lp, lq = logits.double().log_softmax(-1), alternate.double().log_softmax(-1)
        kl.append((lp.exp() * (lp - lq)).sum(-1).cpu())
        if gates:
            saved = [gate.clone() for gate in gates]
            try:
                for gate in gates:
                    gate.zero_()
                disabled.append(token_nll(net(x), y).cpu())
            finally:
                for gate, prior in zip(gates, saved, strict=True):
                    gate.copy_(prior)
    clean_values, swapped, divergence = (torch.cat(v).double() for v in (clean, swap, kl))
    result = {"nll": clean_values.mean().item(),
              "bits_per_byte": clean_values.mean().item() / math.log(2),
              "prefix_swap": [{"target_lags": [lo-cut, lo+15-cut],
                               "delta_nll": (swapped-clean_values)[:, lo:lo+16].mean().item(),
                               "predictive_kl": divergence[:, lo:lo+16].mean().item()}
                              for lo in range(cut, WIDTH, 16)]}
    if disabled:
        result["gate_off_delta_nll"] = (torch.cat(disabled).double()-clean_values).mean().item()
        result["final_gate_scales"] = [float(gate.tanh()) for gate in gates]
    return result


def held(root, output, seed, device, smoke):
    selected = (seed,) if smoke else SEEDS
    for other in selected:
        if not (output / str(other) / "fit.safe.json").is_file():
            raise ValueError(f"Missing completed fit for {other}")
    age = 3 if smoke else AGES[-1]
    directory = output / str(seed)
    provenance = json.loads((directory / "fit.safe.json").read_text())
    rows, seal = windows(raw_source(root, "test"), "test", 741043, 32 if smoke else 1024)
    result = {"test_sha256": seal, "targets": len(rows)*WIDTH, "arms": {}}
    for arm in ARMS:
        state = torch.load(directory / f"{arm}-{age}.pt", weights_only=True, map_location="cpu")
        assert (state["seed"], state["arm"], state["step"], state["train_sha256"]) == (
            seed, arm, age, provenance["train_sha256"])
        net = model(arm, seed).to(device)
        net.load_state_dict(state["weights"])
        result["arms"][arm] = intervention(net, rows, device)
    atomic_json(directory / "test.safe.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("fit", "held", "fixture"))
    p.add_argument("corpus", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("seed", type=int, choices=SEEDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if args.role != "fixture" else "cpu")
    if args.role == "fixture":
        # Separately pin generated bytes. The end-to-end smoke run uses only these generated splits.
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            for i, role in enumerate(FILES):
                name, _, _ = FILES[role]
                rng = np.random.default_rng(i)
                stories = rng.integers(32, 125, size=(48, WIDTH+27), dtype=np.uint8)
                material = MARK + MARK.join(story.tobytes() for story in stories) + MARK
                (path / name).write_bytes(material)
                FILES[role] = name, len(material), sha256(material).hexdigest()
            x = torch.arange(WIDTH).repeat(2, 1)
            mapped = shaped(x.float())
            torch.testing.assert_close(mapped.norm(dim=-1), x.float().norm(dim=-1))
            identity = bank(args.seed, False)
            nonlinear = bank(args.seed, True)
            torch.testing.assert_close(identity(x), nonlinear(x), rtol=0, atol=0)
            fit(path, args.output, args.seed, device, True)
            held(path, args.output, args.seed, device, True)
    elif args.role == "fit":
        fit(args.corpus, args.output, args.seed, device, False)
    else:
        held(args.corpus, args.output, args.seed, device, False)
