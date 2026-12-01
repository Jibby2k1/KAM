#!/usr/bin/env python3
"""Isolate internal top-k validation and CUDA launch overhead at equal updates."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import (
    OPTIONS, ROOT, SOURCE, STEP_BATCH, TASKS, WIDTH, bundle_hash, file_hash, generate, model,
)
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld00-mixed-train-launch-v1"
SEEDS = (917591, 917593, 917611)
STEPS = 1024
WARMUP = 3
CASES = {"T1": ("eager", "graph"), "K1": ("checked-eager", "eager", "graph")}
SOURCES = (*SOURCE, "scripts/profile_kam_mixed_train_launch.py")


def material(seed, phase):
    draws = generate(seed, 5603 if phase == "fit" else 5641,
                     STEPS*STEP_BATCH//len(TASKS) if phase == "fit" else 128, WIDTH)
    pins = {t: bundle_hash(*r) for t,r in zip(TASKS, draws, strict=True)}
    return draws, pins


def freeze(work):
    work.mkdir(parents=True, exist_ok=True)
    write_json(work/"manifest.json", {
        "protocol": PROTOCOL, "seeds": SEEDS, "cases": CASES, "width": WIDTH,
        "steps": STEPS, "batch": STEP_BATCH, "warmup": WARMUP,
        "sources": {p: file_hash(ROOT/p) for p in SOURCES},
        "data": {str(s): {k: material(s,k)[1] for k in ("fit","validation")} for s in SEEDS},
        "quality": {"max_absolute_validation_logprob_delta": .001, "minimum_prediction_agreement": .995},
        "timing_policy": "synchronize before and after all timed updates; include staging copies in graph time",
        "primary": "unchecked K1 graph replay minus widened T1 graph replay per labeled update",
    })


def data_for(seed, plan, device):
    raw, fit_pins = material(seed, "fit")
    valid, test_pins = material(seed, "validation")
    assert {"fit": fit_pins, "validation": test_pins} == plan["data"][str(seed)]
    train = tuple(torch.as_tensor(np.stack([
        r[i].reshape(STEPS, STEP_BATCH//len(TASKS), *r[i].shape[1:]) for r in raw
    ], axis=1).reshape(STEPS, STEP_BATCH, *raw[0][i].shape[1:]), device=device, dtype=torch.long) for i in (0,1))
    held = tuple(torch.as_tensor(np.concatenate([r[i] for r in valid]), device=device, dtype=torch.long) for i in (0,1))
    return train, held


def fitted(arm, case, seed, x, y, held):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    net = model(seed, arm, "cuda")
    if case != "checked-eager":
        for bank in net.memory_layers:
            bank.router.validate_generated_indices = False
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01, fused=True, capturable=True)

    def train_step(tokens, labels):
        opt.zero_grad(set_to_none=True)
        cross_entropy(net(tokens)[:, -1, :OPTIONS], labels).backward()
        opt.step()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(WARMUP):
            train_step(x[i],y[i])
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph_setup = 0.
    if case == "graph":
        start = perf_counter()
        token_stage = x[WARMUP].clone()
        label_stage = y[WARMUP].clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            train_step(token_stage, label_stage)
        torch.cuda.synchronize()
        graph_setup = perf_counter()-start
    else:
        graph = None
    assert {int(s["step"]) for s in opt.state.values()} == {WARMUP}
    gpu_start, gpu_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    gpu_start.record()
    start = perf_counter()
    for i in range(WARMUP, STEPS):
        if graph is None:
            train_step(x[i], y[i])
        else:
            token_stage.copy_(x[i])
            label_stage.copy_(y[i])
            graph.replay()
    gpu_end.record()
    torch.cuda.synchronize()
    seconds = perf_counter()-start
    elapsed_gpu_bounds = gpu_start.elapsed_time(gpu_end)*.001
    peak = torch.cuda.max_memory_allocated()
    assert {int(s["step"]) for s in opt.state.values()} == {STEPS}
    with torch.inference_mode():
        logits = torch.cat([net(b)[:, -1, :OPTIONS] for b in held[0].split(64)]).float()
        p = logits.log_softmax(-1)
        loss = cross_entropy(logits,held[1]).item()
    return p.cpu(), {
        "seconds_including_queued_kernels": seconds, "gpu_stream_elapsed_seconds": elapsed_gpu_bounds,
        "graph_setup_seconds": graph_setup, "peak_gpu_bytes": peak, "heldout_nll": loss,
        "heldout_accuracy": float((logits.argmax(-1) == held[1]).float().mean()),
        "optimizer_step_count": STEPS, "timed_updates": STEPS-WARMUP,
        "routed_index_policy": "generated exact top-k only",
    }


def run(work, seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    path = work/"manifest.json"
    lock = read(path)
    assert lock["protocol"] == PROTOCOL and all(file_hash(ROOT/f) == h for f,h in lock["sources"].items())
    (x,y), valid = data_for(seed, lock, "cuda")
    rows = {}
    for index, arm in enumerate(CASES):
        cases = CASES[arm]
        order = (index+SEEDS.index(seed)) % len(cases)
        found = {c: fitted(arm, c, seed, x, y, valid) for c in (*cases[order:],*cases[:order])}
        eager = found["eager"][0]
        for name,(p,r) in found.items():
            error = float((p-eager).abs().max())
            agreement = float((p.argmax(-1)==eager.argmax(-1)).float().mean())
            r |= {"logprob_diff_vs_unchecked_eager": error, "prediction_agreement_vs_unchecked_eager": agreement,
                  "quality_equivalent": error <= lock["quality"]["max_absolute_validation_logprob_delta"]
                        and agreement >= lock["quality"]["minimum_prediction_agreement"]}
        rows[arm] = {c: v for c,(_logits,v) in found.items()}
    write_json(work/f"ld-mixed-launch-{seed}.json", {
        "protocol": PROTOCOL, "seed": seed, "manifest_sha256": file_hash(path),
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "measurements": rows,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "run"))
    p.add_argument("work", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    a = p.parse_args()
    if a.phase == "freeze":
        freeze(a.work)
    else:
        run(a.work, a.seed)
