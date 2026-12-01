#!/usr/bin/env python3
"""Reference and parameter-matched modular-addition training trajectories."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from kam.memory.sparse_kam import SparseMemoryConfig, SparseSeparableMemory

PROTOCOL = "kam-ld03-modular-addition-v1"
PRIME = 113
WIDTH = 128
HEADS = 4
SUPPORTS = 64
SEEDS = (575101, 575107, 575113)
ARMS = ("T0", "T1", "K1")
AGES = (0, 10, 30, 100, 300, 600, 1000, 1500, 2000, 3000, 4000, 5000, 6000,
        8000, 10000, 12000, 14000, 16000, 18000, 20000, 24000, 28000, 32000, 36000, 40000)
GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, row):
    import json

    staged = path.with_suffix(".pending")
    staged.write_text(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    staged.replace(path)


def read(path):
    import json

    return json.loads(path.read_text())


def panels(seed, split, p=PRIME):
    grid = np.indices((p, p)).reshape(2, -1).T
    generator = np.random.default_rng(seed + 22971)
    if split == "ordered":
        fitting = generator.permutation(p * p)[:int(.3 * p * p)]
        train = np.zeros(p * p, dtype=bool)
        train[fitting] = True
    else:
        assert split == "grouped"
        a, b = grid.T
        group = np.minimum(a, b) * p + np.maximum(a, b)
        groups = np.unique(group)
        keeping = generator.permutation(groups)[:int(.3 * len(groups))]
        train = np.isin(group, keeping)
        assert np.array_equal(train.reshape(p, p), train.reshape(p, p).T)
    rows = np.column_stack((grid, np.full(len(grid), p)))
    target = (grid[:, 0] + grid[:, 1]) % p
    return rows, target, train


class GrokkingDecoder(nn.Module):
    """One causal block with learned positions, untied matrices and ReLU."""

    def __init__(self, seed, arm, modulus=PRIME):
        super().__init__()
        assert arm in ARMS
        d = WIDTH
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.tokens = nn.Embedding(modulus + 1, d)
            self.positions = nn.Parameter(torch.empty(3, d))
            nn.init.normal_(self.tokens.weight, std=d ** -.5)
            nn.init.normal_(self.positions, std=d ** -.5)
            self.attn_qkv = nn.Linear(d, 3 * d, bias=False)
            self.attn_out = nn.Linear(d, d, bias=False)
            self.readout = nn.Linear(d, modulus, bias=False)
            inner = 512 + (SUPPORTS if arm == "T1" else 0)
            self.ff_in = nn.Linear(d, inner, bias=False)
            self.ff_out = nn.Linear(inner, d, bias=False)
            if arm == "K1":
                self.bank = SparseSeparableMemory(SparseMemoryConfig(d_model=d, num_supports=SUPPORTS), seed=seed+101)
            else:
                self.bank = None

    def forward(self, operands, *, all_queries=False, use_bank=True):
        x = self.tokens(operands) + self.positions
        query, key, value = (t.unflatten(-1, (HEADS, WIDTH // HEADS)).transpose(1, 2)
                             for t in self.attn_qkv(x).chunk(3, dim=-1))
        if all_queries:
            read = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        else:
            query = query[:, :, -1:]
            read = F.scaled_dot_product_attention(query, key, value)
            x = x[:, -1:]
        read = read.transpose(1, 2).reshape_as(x)
        h = (x + self.attn_out(read))[:, -1]
        h = h + self.ff_out(self.ff_in(h).relu())
        if self.bank is not None and use_bank:
            h = h + self.bank(h, return_diagnostics=False)
        return self.readout(h)


def fixture():
    seed = SEEDS[0]
    a, y, t = panels(seed, "grouped")
    assert len(a) == PRIME**2 and (a[:, :2].sum(axis=1) % PRIME == y).all()
    assert not (t.reshape(PRIME, PRIME) & ~t.reshape(PRIME, PRIME).T).any()
    ids = torch.from_numpy(a[:8].copy())
    t0, t1, k1 = [GrokkingDecoder(seed, arm).double() for arm in ARMS]
    np0, np1, nk = [sum(p.numel() for p in m.parameters()) for m in (t0, t1, k1)]
    assert abs(nk - np1) / nk < .005
    native = t0(ids)
    full = t0(ids, all_queries=True)
    torch.testing.assert_close(native, full, atol=2e-15, rtol=1e-13)
    for left, right in zip(torch.autograd.grad(native.square().sum(), t0.parameters()),
                           torch.autograd.grad(full.square().sum(), t0.parameters()), strict=True):
        torch.testing.assert_close(left, right, atol=2e-15, rtol=1e-13)
    torch.testing.assert_close(t0(ids), k1(ids), atol=0., rtol=0.)
    angles = 2 * np.pi * np.arange(PRIME) / PRIME
    aa, bb = angles[a[:, 0]], angles[a[:, 1]]
    cosine = np.cos(aa) * np.cos(bb) - np.sin(aa) * np.sin(bb)
    sine = np.sin(aa) * np.cos(bb) + np.cos(aa) * np.sin(bb)
    predictions = (cosine[:, None] * np.cos(angles) + sine[:, None] * np.sin(angles)).argmax(axis=-1)
    assert np.array_equal(predictions, y)
    return {"T0": np0, "T1": np1, "K1": nk, "trigonometric_correct": len(y)}


def freeze(work, split):
    records = {}
    for seed in SEEDS:
        x, y, t = panels(seed, split)
        work.mkdir(parents=True, exist_ok=True)
        records[str(seed)] = {"train_paired": int(t.sum()), "test_paired": int((~t).sum()),
                              "ordered_swap_exposure": int((~t & t.reshape(PRIME, PRIME).T.reshape(-1)).sum()),
                              "panel_sha256": sha256(x.astype("<i8").tobytes() + y.astype("<i8").tobytes() + bytes(t)).hexdigest()}
    import kam.memory.sparse_kam as implementation

    write(work / "ld-grokking-manifest.json", {"protocol": PROTOCOL, "source_sha256": digest(Path(__file__)),
          "routing_sha256": digest(Path(implementation.__file__)), "prime": PRIME, "panel": split, "seeds": records,
          "arms": ("T0",) if split == "ordered" else ARMS, "ages": AGES, "fixture": fixture(),
          "learning_rate": .001, "weight_decay": 1., "betas": [.9, .98], "fit_precision": "fp32",
          "mechanism_frequencies": 5, "late_test_gate": .95, "early_test_cap": .15,
          "fit_threshold": .99, "minimum_delay_epochs": 1000})


@torch.no_grad()
def evaluate(model, x, y, fitting):
    values = torch.cat([model(block).float() for block in x.split(2048)])
    loss = F.cross_entropy(values, y, reduction="none")
    acc = values.argmax(dim=1) == y
    return {
        "train_nll": float(loss[fitting].mean()), "train_accuracy": float(acc[fitting].float().mean()),
        "test_nll": float(loss[~fitting].mean()), "test_accuracy": float(acc[~fitting].float().mean()),
    }


@torch.no_grad()
def mechanism(model, x, y, fitting):
    native = torch.cat([model(block).float() for block in x[~fitting].split(2048)])
    target = y[~fitting]
    space = model.tokens.weight
    fft = torch.fft.rfft(space[:-1].double(), dim=0)
    mass = fft.abs().square().sum(dim=1)
    active = mass[1:].topk(5).indices + 1
    original = space.detach().clone()
    outcome = {"dominant_embedding_frequencies": active.cpu().tolist(),
               "frequency_mass_share": float(mass[active].sum() / mass[1:].sum())}
    random = torch.Generator(device=x.device)
    random.manual_seed(575221)
    try:
        for kind in ("dominant-removal", "matched-norm-rotation"):
            if kind == "dominant-removal":
                drop = torch.zeros_like(fft)
                drop[active] = fft[active]
                perturbation = torch.fft.irfft(drop, n=PRIME, dim=0)
                norm = perturbation.norm()
            else:
                perturbation = torch.randn(original[:-1].shape, device=x.device, dtype=torch.float64, generator=random)
                perturbation -= perturbation.mean(dim=0)
                perturbation *= norm / perturbation.norm()
            space[:-1].copy_(original[:-1] - perturbation.to(original.dtype))
            observed = torch.cat([model(block).float() for block in x[~fitting].split(2048)])
            outcome[kind] = {"nll_change": float((F.cross_entropy(observed, target) - F.cross_entropy(native, target))),
                             "test_accuracy": float((observed.argmax(dim=-1) == target).float().mean())}
    finally:
        space.copy_(original)
    if model.bank is not None:
        observed = torch.cat([model(block, use_bank=False).float() for block in x[~fitting].split(2048)])
        outcome["bank_removed"] = {"nll_change": float((F.cross_entropy(observed, target) - F.cross_entropy(native, target))),
                                   "test_accuracy": float((observed.argmax(dim=-1) == target).float().mean())}
    return outcome


def graph_step(model, x, y, use_graph):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, betas=(.9, .98), weight_decay=1.,
                                  fused=True, capturable=use_graph)

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()

    if not use_graph:
        return step, 0, optimizer
    # The two warmups and the capture count as fit updates. All share the same full batch.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    # Capturing records the operations. Replay explicitly applies update three.
    graph.replay()
    updated = {int(state["step"]) for state in optimizer.state.values()}
    assert updated == {3}, updated
    return graph.replay, 3, optimizer


def run(work, seed, arm, use_graph):
    import kam.memory.sparse_kam as implementation

    f = work / "ld-grokking-manifest.json"
    lock = read(f)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    assert lock["routing_sha256"] == digest(Path(implementation.__file__))
    assert arm in lock["arms"]
    device = torch.device("cuda")
    assert torch.cuda.get_device_name() == GPU, torch.cuda.get_device_name()
    x, y, t = panels(seed, lock["panel"])
    hashed = sha256(x.astype("<i8").tobytes() + y.astype("<i8").tobytes() + bytes(t)).hexdigest()
    assert hashed == lock["seeds"][str(seed)]["panel_sha256"]
    x, y, t = (torch.as_tensor(v, device=device) for v in (x, y, t))
    training, targets = x[t], y[t]
    model = GrokkingDecoder(seed, arm).to(device)
    assert sum(p.numel() for p in model.parameters()) == lock["fixture"][arm]
    scores = {"0": evaluate(model, x, y, t)}
    snapshots = work / "snapshots" / f"{seed}-{arm}"
    snapshots.mkdir(parents=True, exist_ok=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    step, done, optimizer = graph_step(model, training, targets, use_graph)
    for age in AGES[1:]:
        for _ in range(done, age):
            step()
        done = age
        torch.cuda.synchronize()
        assert {int(s["step"]) for s in optimizer.state.values()} == {age}
        score = evaluate(model, x, y, t)
        if age in (1000, 4000, 10000, 20000, AGES[-1]):
            file = snapshots / f"{age}.pt"
            torch.save({"age": age, "state": model.state_dict()}, file)
            score["snapshot_sha256"] = digest(file)
            score["mechanism"] = mechanism(model, x, y, t)
        assert all(np.isfinite(score[k]) for k in ("train_nll", "test_nll"))
        scores[str(age)] = score
        if age % 2000 == 0:
            print(seed, arm, age, score["train_accuracy"], score["test_accuracy"], flush=True)
    write(work / f"ld-grokking-{seed}-{arm}.json", {
        "protocol": PROTOCOL, "source_sha256": lock["source_sha256"], "manifest_sha256": digest(f),
        "seed": seed, "arm": arm, "device": GPU, "torch": str(torch.__version__), "graph": use_graph,
        "scores": scores, "elapsed_s": perf_counter() - start, "gpu_peak_bytes": torch.cuda.max_memory_allocated(),
    })


def summary(work, out):
    f = work / "ld-grokking-manifest.json"
    lock = read(f)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    table, pins = {}, {f.stem: digest(f)}
    for seed in SEEDS:
        row = {}
        for arm in lock["arms"]:
            file = work / f"ld-grokking-{seed}-{arm}.json"
            r = read(file)
            assert (r["seed"], r["arm"]) == (seed, arm) and r["manifest_sha256"] == digest(f)
            pins[file.stem] = digest(file)
            seq = r["scores"]
            fit = next((a for a in AGES if seq[str(a)]["train_accuracy"] >= .99), None)
            stable = next((a for a, b in zip(AGES, AGES[1:]) if min(seq[str(a)]["test_accuracy"],
                         seq[str(b)]["test_accuracy"]) >= .95), None)
            preceded = fit is not None and seq[str(fit)]["test_accuracy"] <= .15
            delayed = preceded and stable is not None and stable - fit >= 1000
            row[arm] = {"first_fit": fit, "first_stable_heldout": stable, "delayed_generalization": delayed,
                        "final_test_accuracy": seq[str(AGES[-1])]["test_accuracy"], "trace": seq,
                        "elapsed_s": r["elapsed_s"], "gpu_peak_bytes": r["gpu_peak_bytes"]}
        table[str(seed)] = row
    ref = sum(result["T0"]["delayed_generalization"] for result in table.values())
    write(out, {"protocol": PROTOCOL, "split": lock["panel"], "raw_sha256": pins,
                "reference_gate": ref >= 2 if lock["panel"] == "ordered" else None, "results": table})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fixture", "freeze", "run", "summary"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--split", choices=("ordered", "grouped"), default="ordered")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    if args.phase == "fixture":
        torch.set_num_threads(1)
        print(fixture())
    elif args.phase == "freeze":
        torch.set_num_threads(1)
        freeze(args.work, args.split)
    elif args.phase == "run":
        run(args.work, args.seed, args.arm, not args.eager)
    else:
        summary(args.work, args.output)
