#!/usr/bin/env python3
"""Confirm rotary copy extrapolation and test whether the fitted bank causes it."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from audit_kam_mixed_support_use import turn_off
from kam.data.markov_induction import posterior_predictive
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import (
    ALPHA, ARMS, OPTIONS, ROOT, SOURCE, STEP_BATCH, STEPS, TASKS, WIDTH,
    bundle_hash, file_hash, generate, measure, model,
)
from kam_mixed_position_training import set_offsets
from kam.transformer.positional_controls import RotaryCausalAttention
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld04-06-mixed-rotary-replication-v1"
SEEDS = (855191, 855223, 855233, 855241, 855269)
WIDTHS = (48, 80, 112, 160)
PANEL = 1024
SOURCES = (*SOURCE, "scripts/kam_mixed_rotary_replication.py",
           "scripts/audit_kam_mixed_support_use.py", "scripts/kam_mixed_position_training.py",
           "kam/transformer/positional_controls.py")


def material(device=None):
    hashes, data = {}, {}
    for width in WIDTHS:
        episodes = generate(855271, 4801, PANEL, width)
        hashes[str(width)] = {t: bundle_hash(*part) for t, part in zip(TASKS, episodes, strict=True)}
        if device is not None:
            x = episodes[0][0][:, 1:].astype(np.int64)
            oracle = posterior_predictive(x, np.full((OPTIONS, OPTIONS), ALPHA))[:, -1]
            data[width] = ([(torch.as_tensor(x, device=device, dtype=torch.long), y)
                            for x, y in episodes], oracle)
    return hashes, data


def freeze(work):
    work.mkdir(parents=True, exist_ok=True)
    write_json(work/"manifest.json", {
        "protocol": PROTOCOL, "seeds": SEEDS, "arms": ARMS,
        "sources": {p: file_hash(ROOT/p) for p in SOURCES},
        "steps": STEPS, "labels_per_step": STEP_BATCH, "train_width": WIDTH,
        "test_widths": WIDTHS, "test_episodes_per_task": PANEL, "test_sha256": material()[0],
        "training": "AdamW lr 0.001 weight decay 0.01, identical rotary backbone and batches per seed",
        "primary": "width-112 delayed copy K1 minus parameter-matched T1 accuracy",
        "primary_min_delta": .10, "minimum_positive_seeds": 4,
        "causal": "width-112 delayed copy native K1 minus both K1 residual gates clamped to zero",
        "causal_min_delta": .05,
        "retrieval_delay_range": [4, 19],
        "uncertainty": "paired episode bootstrap and a separate paired seeds-and-episodes bootstrap",
    })


def rotary(net, device):
    net.position = torch.nn.Identity()
    for block in net.blocks:
        block.attn = RotaryCausalAttention(block.attn, minimum=-48, maximum=max(WIDTHS)+48).to(device)


@torch.inference_mode()
def audit_translation(net, sample):
    torch.set_float32_matmul_precision("highest")
    try:
        original = net(sample)
        set_offsets(net, 32, "rotary-trained")
        shifted = net(sample)
        torch.testing.assert_close(original, shifted, atol=1e-4, rtol=1e-4)
        return float((original-shifted).abs().max())
    finally:
        set_offsets(net, 0, "rotary-trained")
        torch.set_float32_matmul_precision("high")


def run(work, arm, seed, smoke=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    lock = work/"manifest.json"
    p = read(lock)
    assert p["protocol"] == PROTOCOL and all(file_hash(ROOT/f) == h for f, h in p["sources"].items())
    device = torch.device("cpu" if smoke else "cuda")
    net = model(seed, arm, device)
    rotary(net, device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01, fused=not smoke)
    n = 4 if smoke else STEPS
    raw = generate(seed, 4813, n*STEP_BATCH//len(TASKS), WIDTH)
    pins = {t: bundle_hash(*part) for t, part in zip(TASKS, raw, strict=True)}
    x, y = (torch.as_tensor(np.stack([
        part[i].reshape(n, STEP_BATCH//len(TASKS), *part[i].shape[1:]) for part in raw
    ], axis=1).reshape(n, STEP_BATCH, *raw[0][i].shape[1:]), device=device, dtype=torch.long) for i in (0, 1))
    if not smoke:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for t in range(n):
        opt.zero_grad(set_to_none=True)
        cross_entropy(net(x[t])[:, -1, :OPTIONS], y[t]).backward()
        opt.step()
    if not smoke:
        torch.cuda.synchronize()
    elapsed = perf_counter()-start
    peak = torch.cuda.max_memory_allocated() if not smoke else 0
    hashes, test = material(device)
    assert hashes == p["test_sha256"]
    translation_error = audit_translation(net, test[WIDTH][0][1][0][:8])
    native = measure(net, test, True)
    if net.memory_layers:
        with turn_off(net):
            disabled = measure(net, test, True)
    else:
        disabled = None
    key = f"{'smoke-' if smoke else ''}ld-rotary-{arm}-{seed}"
    checkpoint = work/f"{key}.pt"
    staging = checkpoint.with_suffix(".pending")
    torch.save({"model": net.state_dict(), "optimizer": opt.state_dict(),
                "manifest_sha256": file_hash(lock)}, staging)
    staging.replace(checkpoint)
    write_json(work/f"{key}.json", {
        "protocol": PROTOCOL, "manifest_sha256": file_hash(lock), "arm": arm, "seed": seed,
        "steps": n, "labels": n*STEP_BATCH, "train_data_sha256": pins,
        "native": native, "disabled": disabled, "train_seconds": elapsed,
        "training_peak_gpu_bytes": peak, "parameters": sum(v.numel() for v in net.parameters()),
        "translation_max_logit_error": translation_error, "checkpoint_sha256": file_hash(checkpoint),
        "gpu": torch.cuda.get_device_name() if not smoke else None,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "run", "smoke"))
    cli.add_argument("work", type=Path)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    a = cli.parse_args()
    if a.phase == "freeze":
        freeze(a.work)
    else:
        run(a.work, a.arm, a.seed, a.phase == "smoke")
