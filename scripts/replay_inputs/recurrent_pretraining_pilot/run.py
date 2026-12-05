"""Matched next-token training on the repository's hidden-switch Markov source."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from kam.data.markov_switching import draw, weighted_switch_predictive
from kam.memory import SparseMemoryConfig, SparseSeparableMemory
from kam.transformer.config import TransformerConfig
from kam.transformer.decoder import ModernDecoder
from kam.transformer.layers import RMSNorm

SEEDS = (732801, 732811, 732821)
ARMS = ("dot", "kam", "gru")
STEPS, BATCH, WIDTH, V = 96, 16, 48, 8
AGES = (0, 8, 24, 48, 96)
SETTINGS = {"held": (48, .5, tuple(range(12, 37, 4))),
            "shift": (96, .2, tuple(range(24, 73, 6)))}
CFG = TransformerConfig(d_model=32, n_heads=4, n_layers=2, d_ff=64, vocab_size=V,
                        max_seq_len=96, positional_encoding="sinusoidal")


class RecurrentDecoder(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.embed = nn.Embedding(V, 32)
        self.recurrent = nn.GRU(32, hidden, batch_first=True)
        self.norm = RMSNorm(hidden, CFG.norm_eps)
        self.out = nn.Linear(hidden, V, bias=False)

    def forward(self, tokens, reset=None):
        embedded = self.embed(tokens)
        if reset is None:
            state, _ = self.recurrent(embedded)
        else:
            earlier, _ = self.recurrent(embedded[:, :reset])
            later, _ = self.recurrent(embedded[:, reset:])
            state = torch.cat((earlier, later), dim=1)
        return self.out(self.norm(state))


def size(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def rng(seed):
    torch.manual_seed(seed)


def models(seed):
    rng(seed)
    inherited = ModernDecoder(CFG)
    bank = SparseMemoryConfig(d_model=32, num_supports=16, top_k=4, geometry_mode="learned_full")
    inherited.memory_layers.extend(SparseSeparableMemory(bank, seed=seed+i) for i in range(CFG.n_layers))
    target = size(inherited)
    # Count each candidate directly to preserve the public decoder's parameter conventions.
    wider = min(range(64, 96), key=lambda w: abs(size(ModernDecoder(replace(CFG, d_ff=w))) - target))
    hidden = min(range(32, 160), key=lambda h: abs(size(RecurrentDecoder(h)) - target))
    rng(seed)
    dot = ModernDecoder(replace(CFG, d_ff=wider))
    same = {k: v for k, v in inherited.state_dict().items()
            if k in dot.state_dict() and v.shape == dot.state_dict()[k].shape}
    dot.load_state_dict(same, strict=False)
    rng(seed)
    recurrent = RecurrentDecoder(hidden)
    arms = {"dot": dot, "kam": inherited, "gru": recurrent}
    if max(abs(size(arm) - target) / target for arm in arms.values()) > .03:
        raise ValueError("Model sizes do not meet the three-percent pilot match")
    return arms


def make(seed, rows, context, concentration, switches):
    return draw(seed, rows, context, V, concentration, switches)


def panel(seed, name, rows):
    context, c, switches = SETTINGS[name]
    episode = make(seed, rows, context, c, switches)
    p, switched = weighted_switch_predictive(episode.symbols[:, :-1], V, c, switches)
    return episode, p, switched


@torch.inference_mode()
def measure(model, data, reset=None):
    episode, bayes, _ = data
    x = torch.from_numpy(episode.symbols[:, :-1].copy())
    outputs, states = [], []
    layer = model.norm if isinstance(model, RecurrentDecoder) else model.final_norm
    def save(_module, _inputs, hidden):
        states.append(hidden.cpu().numpy())
    handle = layer.register_forward_hook(save)
    model.eval()
    try:
        for item in x.split(32):
            logits = model(item, reset=reset) if reset is not None else model(item)
            outputs.append(logits.double().log_softmax(-1).numpy())
    finally:
        handle.remove()
    logp = np.concatenate(outputs, axis=0)
    expected = -np.sum(episode.active_probabilities() * logp, axis=2)
    nll = -np.take_along_axis(logp, episode.symbols[:, 1:, None], axis=2).squeeze(2)
    excess = np.sum(bayes * (np.log(bayes) - logp), axis=2)
    return {"nll": nll, "expected": expected, "bayes_kl": excess}, np.concatenate(states, axis=0)


def summary(terms, slc=slice(None)):
    return {name: float(values[:, slc].mean()) for name, values in terms.items()}


def plot_coordinates(reference, observed):
    flat = reference.reshape(-1, reference.shape[-1]).astype(float)
    center = flat.mean(axis=0)
    z = flat - center
    values, axes = np.linalg.eigh(z.T @ z)
    pc = axes[:, -2:][:, ::-1]
    pc *= np.sign(pc[np.argmax(np.abs(pc), axis=0), np.arange(2)])
    return ((observed - center) @ pc).tolist(), float(values[-2:].sum()/values.sum())


def main(output):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    probes = {name: panel(732900 + i, name, 96) for i, name in enumerate(SETTINGS)}
    calib = panel(732990, "held", 32)
    groups = [item[0].identities() for item in (*probes.values(), calib)]
    all_ids = {h for pack in groups for h in pack}
    assert len(all_ids) == sum(map(len, groups))
    chart = {"seed": SEEDS[0], "panel": "held", "arms": {}}
    result = {"study": "paired-hidden-switch-pretraining-pilot-v1", "steps": STEPS, "batch": BATCH,
              "width": WIDTH, "parameters": {}, "arms": ARMS, "ages": AGES, "seeds": SEEDS,
              "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "tokens_per_fit": STEPS*BATCH*WIDTH, "fit": {}, "panel_ids": {
                  name: sha256("".join(d[0].identities()).encode()).hexdigest() for name, d in probes.items()}}
    snapshots = output.parent / "snapshots"
    snapshots.mkdir(exist_ok=True)
    contrast = {}
    for seed in SEEDS:
        batches = [make(seed*1000+i, BATCH, *SETTINGS["held"]) for i in range(STEPS)]
        identities = [h for b in batches for h in b.identities()]
        assert not all_ids.intersection(identities) and len(identities) == len(set(identities))
        all_ids.update(identities)
        fit_trace = {"data": sha256("".join(identities).encode()).hexdigest(), "arms": {}}
        for name, model in models(seed).items():
            result["parameters"][name] = size(model)
            opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
            metrics, elapsed, losses = {}, 0., []
            for age in range(STEPS+1):
                if age in AGES:
                    torch.save(model.state_dict(), snapshots/f"{seed}-{name}-{age}.pt")
                    if age == STEPS or age == 0:
                        for panel_name, data in probes.items():
                            totals, hidden = measure(model, data)
                            metrics.setdefault(str(age), {})[panel_name] = summary(totals)
                            if age == STEPS:
                                contrast[seed, name, panel_name] = totals["expected"].mean(axis=1)
                                if name == "gru" and panel_name == "held":
                                    after_reset, _ = measure(model, data, reset=WIDTH//2)
                                    delta = after_reset["expected"][:, WIDTH//2:] - totals["expected"][:, WIDTH//2:]
                                    fit_trace["gru_midpoint_reset_delta_expected_nll"] = float(delta.mean())
                                if seed == SEEDS[0] and panel_name == "held":
                                    _, ref = measure(model, calib)
                                    events = np.flatnonzero(data[0].switch_step == 24)[:8]
                                    if len(events) < 2:
                                        raise ValueError("Fixed same-switch subset unexpectedly too small")
                                    loc, fraction = plot_coordinates(ref, hidden[events])
                                    chart["arms"][name] = {"coordinates": loc, "variance": fraction}
                                    chart["probability"] = data[2][events].tolist()
                    else:
                        totals, _ = measure(model, probes["held"])
                        metrics[str(age)] = {"held": summary(totals)}
                if age == STEPS:
                    break
                start = perf_counter()
                model.train()
                opt.zero_grad(set_to_none=True)
                symbols = torch.from_numpy(batches[age].symbols)
                out = model(symbols[:, :-1])
                loss = F.cross_entropy(out.flatten(0, 1), symbols[:, 1:].reshape(-1))
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
                elapsed += perf_counter()-start
            print(seed, name, size(model), metrics["96"]["held"], flush=True)
            fit_trace["arms"][name] = {"checkpoints": metrics, "train_seconds": elapsed,
                                       "train_nll_by_step": losses}
        result["fit"][str(seed)] = fit_trace
    result["oracle"] = {name: float(-np.sum(item[0].active_probabilities()*np.log(item[1]), axis=2).mean())
                        for name, item in probes.items()}
    result["comparison"] = {}
    boot = np.random.default_rng(733616)
    for name in probes:
        each = {}
        ids = boot.integers(96, size=(10000, 96))
        for model in ("kam", "gru"):
            delta = np.stack([contrast[s, model, name]-contrast[s, "dot", name] for s in SEEDS])
            each[model] = {"expected_nll_difference": float(delta.mean()),
                           "pointwise_95": np.quantile(delta.mean(axis=0)[ids].mean(axis=1), [.025,.975]).tolist(),
                           "by_fit": delta.mean(axis=1).tolist()}
        result["comparison"][name] = each
    result["visual"] = chart
    output.write_text(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
