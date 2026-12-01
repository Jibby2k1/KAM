"""E163 source generation, exact online count reference and frozen feature capture."""
from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from time import perf_counter
import json
import math
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO = Path("/private/tmp/kam-dec01-public.qux912")
MODELS = Path("/private/tmp/kam-dec01/mixed_acquisition")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from kam_mixed_capability_acquisition import model

SETUP = json.loads((ROOT / "design.json").read_bytes())
N = SETUP["choices"]
D = SETUP["feature_width"]
STEPS = SETUP["transitions"]
TASK_MARKER = 64
PAD_MARKER = 69
EYE = np.eye(N, dtype=np.float64)
BIT = 1 << np.arange(N)
ALL = (1 << N) - 1
PARTIAL_MASKS = tuple(
    tuple(np.array([m for m in range(ALL + 1) if m.bit_count() == i and not m & b], dtype=np.intp)
          for b in BIT)
    for i in range(N - 1)
)


def require(condition, text):
    if not condition:
        raise ValueError(text)


def softmax(logits):
    x = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


@dataclass
class Panel:
    states: np.ndarray
    first_map: np.ndarray
    second_map: np.ndarray
    switches: np.ndarray
    spec: dict

    def emissions(self):
        source = self.states[:, :-1]
        ids = np.arange(len(source))[:, None]
        t = np.arange(source.shape[1])[None, :]
        late = (self.switches[:, None] >= 0) & (t >= self.switches[:, None])
        target = np.where(late, self.second_map[ids, source], self.first_map[ids, source])
        noise = self.spec["noise"]
        return noise / N + (1 - noise) * EYE[target]


def episode(spec, transitions=STEPS):
    n = spec["episodes"]
    rng = np.random.default_rng(spec["seed"])
    first = np.stack([rng.permutation(N) for _ in range(n)])
    second = np.stack([rng.permutation(N) for _ in range(n)])
    switches = np.full(n, -1, dtype=np.int64)
    chosen = rng.permutation(n)[:n // 2]
    switches[chosen] = rng.choice(spec["switches"], size=len(chosen))
    states = np.empty((n, transitions + 1), dtype=np.int64)
    states[:, 0] = rng.integers(N, size=n)
    idx = np.arange(n)
    flip = rng.random((n, transitions)) < spec["noise"]
    nuisance = rng.integers(N, size=(n, transitions))
    for t in range(transitions):
        active = np.where((switches >= 0) & (t >= switches), second[idx, states[:, t]], first[idx, states[:, t]])
        states[:, t + 1] = np.where(flip[:, t], nuisance[:, t], active)
    return Panel(states, first, second, switches, spec)


def fixed_projection():
    gaussian = np.random.default_rng(SETUP["projection_seed"]).normal(size=(48, D))
    basis, r = np.linalg.qr(gaussian, mode="reduced")
    basis *= np.sign(np.diag(r))[None, :]
    require(np.allclose(basis.T @ basis, np.eye(D), atol=1e-13, rtol=0.0), "invalid fixed projection")
    return basis


def norm_project(raw, basis):
    z = raw.astype(np.float64) @ basis
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    return z / np.maximum(norm, SETUP["normalization_floor"]), norm[..., 0]


def load_decoder(seed, architecture, digest):
    key = f"{architecture}-{seed}"
    filename = MODELS / key / "4096.pt"
    require(digest(filename) == SETUP["checkpoint_sha256"][key], "decoder checkpoint commitment differs")
    net = model(seed, architecture, "cpu").eval()
    frame = torch.load(filename, weights_only=True, map_location="cpu")
    require(frame["step"] == 4096, "wrong checkpoint update")
    net.load_state_dict(frame["model"], strict=True)
    return net.requires_grad_(False)


def one_forward(net, ids):
    dense, route = [], []

    def dense_hook(_, __, output):
        dense.append(output[0].detach())

    def route_hook(_, __, output):
        route.append(output.detach())

    hooks = [net.blocks[-1].attn.register_forward_hook(dense_hook)]
    if net.memory_layers:
        hooks.append(net.memory_layers[-1].register_forward_hook(route_hook))
    try:
        with torch.inference_mode():
            raw = net(torch.as_tensor(ids, dtype=torch.long))
    finally:
        for handle in hooks:
            handle.remove()
    require(len(dense) == 1 and len(route) == bool(net.memory_layers), "unexpected frozen feature hook count")
    blocks = {"logits": raw[..., :N].cpu().numpy(), "dense": dense[0].cpu().numpy()}
    if route:
        blocks["route"] = route[0].cpu().numpy()
    return blocks


def encode(net, states, basis):
    visible = states[:, :-1]
    visible = np.column_stack((np.full(len(visible), TASK_MARKER), visible))
    require(visible.shape[1] == STEPS + 1 <= net.config.max_seq_len, "decoder input exceeds native width")
    batched = [
        one_forward(net, visible[i:i + SETUP["batch_size"]])
        for i in range(0, len(visible), SETUP["batch_size"])
    ]
    record = {key: np.concatenate([b[key][:, 1:] for b in batched], axis=0) for key in batched[0]}
    require(record["logits"].shape == (len(states), STEPS, N), "wrong causal readout shape")
    norms = {}
    for branch in tuple(key for key in record if key != "logits"):
        record[branch], norm = norm_project(record[branch], basis)
        require(record[branch].shape == (len(states), STEPS, D), "unexpected feature dimension")
        norms[branch] = {"low_norm_rows": int((norm < SETUP["normalization_floor"]).sum()),
                         "mean_projected_norm": float(norm.mean()), "min_projected_norm": float(norm.min())}
    require(all(np.isfinite(v).all() for v in record.values()), "nonfinite frozen values")
    return record, norms


def online(base, z, labels, rate, decay):
    n, width, outputs = base.shape
    require(outputs == N and z.shape == (n, width, D), "mismatched online geometry")
    W = np.zeros((n, N, D), dtype=np.float64)
    require(W.size // n == 256, "online scalar budget differs")
    out = np.empty((n, width, N), dtype=np.float64)
    for t in range(width):
        x = z[:, t]
        p = softmax(base[:, t] + np.einsum("ncd,nd->nc", W, x))
        out[:, t] = p
        gap = EYE[labels[:, t]] - p
        W *= decay
        W += rate * gap[:, :, None] * x[:, None, :]
    return out


def assignment_predict(counts, source, noise):
    """Exact eight-symbol permutation posterior marginalized over 2^8 subsets."""
    likelihood = math.log((1 - noise + noise / N) / (noise / N))
    log_weight = likelihood * counts.astype(np.float64)
    weights = np.exp(log_weight - log_weight.max(axis=2, keepdims=True))
    n = len(source)
    rows = np.arange(n)
    dp = np.zeros((n, ALL + 1), dtype=np.float64)
    dp[:, 0] = 1.0
    for i in range(N - 1):
        other_row = (source + 1 + i) % N
        for dest, b in enumerate(BIT):
            used = PARTIAL_MASKS[i][dest]
            dp[:, used | b] += dp[:, used] * weights[rows, other_row, dest, None]
    scalars = dp[:, ALL ^ BIT] * weights[rows, source]
    total = scalars.sum(axis=1, keepdims=True)
    require(np.all(total > 0), "permutation posterior vanished at float64 precision")
    return noise / N + (1 - noise) * (scalars / total)


def exact_bayes(panel):
    # A boundary at t resets that branch before predicting transition t.
    # It retains prefix evidence through its weight over switch hypotheses.
    states = panel.states
    n, transitions_plus = states.shape
    t_width = transitions_plus - 1
    switch_choices = (-1, *panel.spec["switches"])
    hypoth = len(switch_choices)
    weights = np.broadcast_to(np.array([0.5, *([0.5 / (hypoth - 1)] * (hypoth - 1))]),
                              (n, hypoth)).copy()
    counts = np.zeros((n, hypoth, N, N), dtype=np.int16)
    out = np.empty((n, t_width, N))
    row_ids = np.arange(n)[:, None]
    hyp_ids = np.arange(hypoth)[None, :]
    for t in range(t_width):
        for h, switch in enumerate(switch_choices):
            if t == switch:
                counts[:, h].fill(0)
        source = states[:, t]
        route = assignment_predict(counts.reshape(n * hypoth, N, N), np.repeat(source, hypoth),
                                   panel.spec["noise"]).reshape(n, hypoth, N)
        out[:, t] = np.einsum("nh,nhc->nc", weights, route)
        truth = states[:, t + 1]
        weights *= route[row_ids, hyp_ids, truth[:, None]]
        weights /= weights.sum(axis=1, keepdims=True)
        counts[row_ids, hyp_ids, source[:, None], truth[:, None]] += 1
    return out


def enumeration_reference(panel):
    """Independent full-permutation likelihood over every observed short prefix."""
    perms = np.array(list(permutations(range(N))), dtype=np.intp)
    n, width = panel.states.shape
    noise = panel.spec["noise"]
    switches = (-1, *panel.spec["switches"])
    prior = [0.5, *([0.5 / (len(switches) - 1)] * (len(switches) - 1))]
    out = np.empty((n, width - 1, N))
    for e, seq in enumerate(panel.states):
        for t in range(width - 1):
            source = seq[t]
            numer = np.zeros(N)
            for probability, switch in zip(prior, switches, strict=True):
                if 0 <= switch <= t:
                    start = switch
                    match_prev = perms[:, seq[:switch]] == seq[1:switch+1]
                    w_prev = np.prod(noise / N + (1 - noise) * match_prev, axis=1).mean()
                else:
                    start = 0
                    w_prev = 1.0
                matches = perms[:, seq[start:t]] == seq[start+1:t+1]
                w = np.prod(noise / N + (1 - noise) * matches, axis=1)
                grouped = np.bincount(perms[:, source], weights=w, minlength=N) / len(perms)
                numer += probability * w_prev * (noise / N * w.mean() + (1 - noise) * grouped)
            out[e, t] = numer / numer.sum()
    return out
