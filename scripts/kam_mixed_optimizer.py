#!/usr/bin/env python3
"""Compare AdamW and rectified Adam with independent rate selection."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from kam.data.markov_induction import posterior_predictive
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import (
    ALPHA, OPTIONS, PANEL, ROOT, STEP_BATCH, STEPS, TASKS, WIDTH,
    bundle_hash, file_hash, generate, measure, model,
)
from kam_mixed_rotary_replication import SOURCES, rotary
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld10-mixed-optimizer-v1"
TUNE_SEEDS = (875173, 875179, 875183)
TEST_SEEDS = (875189, 875191, 875201, 875207, 875209)
ARMS = ("K1", "T1")
OPTIMIZERS = ("adamw", "radam")
RATES = (.0003, .001, .003)
WIDTHS = (48, 80, 112)
TRACE = (1, 8, 64, 512, 1024, 2048, 3072, 4096)
FIT_FIELDS = ("attn", "ff", "bank", "gate", "other")
SOURCES = (*SOURCES, "scripts/kam_mixed_optimizer.py")


def material(split, device=None):
    panel_seed = 875213 if split == "development" else 875221
    hashes, samples = {}, {}
    for width in WIDTHS:
        rows = generate(panel_seed, 5177, PANEL, width)
        hashes[str(width)] = {t: bundle_hash(*part) for t, part in zip(TASKS, rows, strict=True)}
        if device is not None:
            prefix = rows[0][0][:, 1:].astype(np.int64)
            oracle = posterior_predictive(prefix, np.full((OPTIONS, OPTIONS), ALPHA))[:, -1]
            samples[width] = ([(torch.as_tensor(x, device=device, dtype=torch.long), y)
                               for x, y in rows], oracle)
    return hashes, samples


def freeze(work):
    work.mkdir(parents=True, exist_ok=True)
    write_json(work/"manifest.json", {
        "protocol": PROTOCOL, "sources": {p: file_hash(ROOT/p) for p in SOURCES},
        "tune_seeds": TUNE_SEEDS, "test_seeds": TEST_SEEDS, "arms": ARMS,
        "optimizers": OPTIMIZERS, "rates": RATES, "training_steps": STEPS,
        "labels_per_step": STEP_BATCH, "train_width": WIDTH, "widths": WIDTHS, "trace": TRACE,
        "schedule": "constant within every run", "betas": [.9, .999], "epsilon": 1e-8, "weight_decay": .01,
        "parameter_policy": "same optimizer math for every trainable parameter, including scales, biases and keys",
        "implementation": "native fused AdamW and native foreach RAdam, decoupled weight decay for both",
        "selection": "macro development NLL over all three widths, four tasks and three paired tuning seeds",
        "primary": "(RAdam minus AdamW for K1) minus (RAdam minus AdamW for T1), macro held-out NLL",
        "minimum_nll_gain": .03, "minimum_favorable_seeds": 4,
        "panels": {s: material(s)[0] for s in ("development", "test")},
    })


def new_optimizer(kind, net, rate, gpu):
    params = [p for p in net.parameters() if p.requires_grad]
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=rate, weight_decay=.01, fused=gpu)
    return torch.optim.RAdam(params, lr=rate, weight_decay=.01, decoupled_weight_decay=True, foreach=gpu)


def module_groups(net):
    groups = {k: [] for k in FIT_FIELDS}
    for name, p in net.named_parameters():
        if name.startswith("memory_layers."):
            group = "gate" if ".gate." in name else "bank"
        elif ".attn." in name or ".norm_attn." in name:
            group = "attn"
        elif ".ff." in name or ".norm_ff." in name:
            group = "ff"
        else:
            group = "other"
        groups[group].append(p)
    return {k: ps for k, ps in groups.items() if ps}


def norms(groups, before):
    result = {}
    for key, params in groups.items():
        previous = before[key]
        norm = sum(float(p.square().sum()) for p in previous) ** .5
        gradient = sum(float(p.grad.detach().square().sum()) for p in params if p.grad is not None) ** .5
        change = sum(float((p.detach()-old).square().sum()) for p, old in zip(params, previous, strict=True)) ** .5
        result[key] = {"weight_l2": norm, "gradient_l2": gradient, "update_l2": change,
                       "update_per_weight": change/norm if norm else None,
                       "update_per_gradient": change/gradient if gradient else None}
    return result


def macro(rows):
    return float(np.mean([v["nll"] for tasks in rows.values() for v in tasks.values()]))


def run(work, phase, arm, kind, seed, smoke):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    lock = work/"manifest.json"
    plan = read(lock)
    assert plan["protocol"] == PROTOCOL and all(file_hash(ROOT/p) == h for p, h in plan["sources"].items())
    device = torch.device("cpu" if smoke else "cuda")
    rates = RATES
    selection = None
    if phase == "test":
        selection_file = work/"selection.json"
        selection = read(selection_file)
        assert selection["manifest_sha256"] == file_hash(lock)
        rates = (selection["selected"][f"{arm}-{kind}"]["rate"],)
    n = 8 if smoke else STEPS
    raw = generate(seed, 5189, n*STEP_BATCH//len(TASKS), WIDTH)
    pins = {t: bundle_hash(*p) for t, p in zip(TASKS, raw, strict=True)}
    x, y = (torch.as_tensor(np.stack([
        part[i].reshape(n, STEP_BATCH//len(TASKS), *part[i].shape[1:]) for part in raw
    ], axis=1).reshape(n, STEP_BATCH, *raw[0][i].shape[1:]), device=device, dtype=torch.long) for i in (0, 1))
    hashes, dev = material("development", device)
    assert hashes == plan["panels"]["development"]
    if phase == "test":
        hashes, test = material("test", device)
        assert hashes == plan["panels"]["test"]
    rows = []
    for rate in rates:
        net = model(seed, arm, device)
        rotary(net, device)
        opt = new_optimizer(kind, net, rate, not smoke)
        groups = module_groups(net)
        trace = {}
        accumulated = 0.
        if not smoke:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for step in range(1, n+1):
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(net(x[step-1])[:, -1, :OPTIONS], y[step-1])
            loss.backward()
            if step in TRACE:
                before = {k: [v.detach().clone() for v in ps] for k, ps in groups.items()}
            opt.step()
            if step in TRACE:
                if not smoke:
                    torch.cuda.synchronize()
                accumulated += perf_counter()-start
                record = {"train_seconds": accumulated, "train_loss": float(loss.detach()),
                          "modules": norms(groups, before)}
                if step >= 512:
                    record["development"] = macro(measure(net, dev, False))
                trace[str(step)] = record
                if not smoke:
                    torch.cuda.synchronize()
                start = perf_counter()
        dev_scores = measure(net, dev, False)
        if phase == "test":
            heldout = measure(net, test, True)
        else:
            heldout = None
        rows.append({"rate": rate, "development_macro_nll": macro(dev_scores), "development": dev_scores,
                     "test": heldout, "trace": trace, "parameters": sum(p.numel() for p in net.parameters()),
                     "allocated_peak_gpu_bytes": torch.cuda.max_memory_allocated() if not smoke else 0})
    name = f"{'smoke-' if smoke else ''}ld-opt-{phase}-{arm}-{kind}-{seed}"
    write_json(work/f"{name}.json", {
        "protocol": PROTOCOL, "manifest_sha256": file_hash(lock), "phase": phase, "arm": arm,
        "optimizer": kind, "seed": seed, "steps": n, "labels": n*STEP_BATCH,
        "selection_sha256": file_hash(selection_file) if selection else None,
        "train_sha256": pins, "fits": rows, "gpu": torch.cuda.get_device_name() if not smoke else None,
    })


def select(work):
    lock = work/"manifest.json"
    signature = file_hash(lock)
    cells, digests = {}, {}
    for arm in ARMS:
        for kind in OPTIMIZERS:
            raw = [work/f"ld-opt-tune-{arm}-{kind}-{s}.json" for s in TUNE_SEEDS]
            scores = []
            for seed, path in zip(TUNE_SEEDS, raw, strict=True):
                r = read(path)
                assert r["manifest_sha256"] == signature and r["phase"] == "tune"
                assert r["steps"] == STEPS and r["labels"] == STEPS*STEP_BATCH
                assert (r["arm"], r["optimizer"], r["seed"]) == (arm, kind, seed)
                assert [c["rate"] for c in r["fits"]] == list(RATES)
                scores.append([c["development_macro_nll"] for c in r["fits"]])
                digests[path.stem] = file_hash(path)
            mean = np.mean(scores, axis=0).tolist()
            best = int(np.argmin(mean))
            cells[f"{arm}-{kind}"] = {"rate": RATES[best], "rates": RATES, "mean_nll": mean, "seed_nll": scores}
    write_json(work/"selection.json", {"protocol": PROTOCOL, "manifest_sha256": signature,
                                      "raw_sha256": digests, "selected": cells})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "tune", "select", "test", "smoke"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--optimizer", choices=OPTIMIZERS)
    parser.add_argument("--seed", type=int, choices=(*TUNE_SEEDS, *TEST_SEEDS))
    a = parser.parse_args()
    if a.phase == "freeze":
        freeze(a.work)
    elif a.phase == "select":
        select(a.work)
    else:
        run(a.work, "tune" if a.phase == "smoke" else a.phase, a.arm, a.optimizer, a.seed, a.phase == "smoke")
