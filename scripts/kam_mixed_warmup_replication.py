#!/usr/bin/env python3
"""Replicate warm-up and isolate the bank's backward path into the backbone."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from kam.data.markov_induction import posterior_predictive
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import ALPHA, OPTIONS, ROOT, SOURCE, STEP_BATCH, STEPS, TASKS, WIDTH, bundle_hash, file_hash, generate, measure, model
from kam_mixed_sparse_warmup import group, topk, turn_off
from prepare_kam_qasper_sufficiency import read
from summarize_kam_mixed_rotary_replication import paired_intervals


PROTOCOL = "kam-ld07-warmup-gradient-replication-v1"
SEEDS = (1031903, 1031921, 1031927, 1031947, 1031959)
WIDTHS = (48, 80)
PANEL = 1024
SPECS = {
    "static-1": ("static", 1, False),
    "static-3": ("static", 3, False),
    "annealed-1": ("annealed", 1, False),
    "annealed-3": ("annealed", 3, False),
    "annealed-3-detached": ("annealed", 3, True),
}
AGES = (1, 2, 4, 32, 128, 384, 768, 1024, 2048, 4096)
EXTRA_SOURCES = ("scripts/kam_mixed_sparse_warmup.py", "scripts/audit_kam_mixed_support_use.py",
                 "scripts/kam_mixed_warmup_replication.py", "scripts/summarize_kam_mixed_rotary_replication.py",
                 "slurm/mixed_warmup_replication.sbatch")
MIN_UTILITY = .005
MIN_ACCURACY = .02


def detach_query(_layer, args):
    return (args[0].detach(), *args[1:])


def panel_inputs(device=None, count=PANEL):
    data, signatures = {}, {}
    for width in WIDTHS:
        cases = generate(1032097, 7931, PANEL, width)
        signatures[str(width)] = {task: bundle_hash(*row) for task, row in zip(TASKS, cases, strict=True)}
        if device is not None:
            selected = [(x[:count], targets[:count]) for x, targets in cases]
            reference = posterior_predictive(selected[0][0][:, 1:].astype(np.int64),
                                              np.full((OPTIONS, OPTIONS), ALPHA))[:, -1]
            data[width] = ([(torch.as_tensor(x, dtype=torch.long, device=device), y) for x, y in selected],
                           reference)
    return signatures, data


def fixture():
    torch.set_num_threads(1)
    net = model(SEEDS[0], "K1", "cpu")
    layer = net.memory_layers[0]
    layer.gate.logit.data.fill_(.25)
    rng = torch.Generator().manual_seed(1031963)
    q = torch.randn(3, 7, layer.config.d_model, generator=rng, requires_grad=True)
    parameters = tuple(layer.parameters())
    incoming = torch.randn(q.shape, generator=rng)
    output = layer(q)
    gradient = torch.autograd.grad((output * incoming).sum(), (q, *parameters))
    with layer.register_forward_pre_hook(detach_query):
        detached = layer(q)
        stopped = torch.autograd.grad((detached * incoming).sum(), (q, *parameters), allow_unused=True)
    assert torch.equal(output, detached) and gradient[0].norm().item() > 0 and stopped[0] is None
    assert all(torch.equal(a, b) for a, b in zip(gradient[1:], stopped[1:], strict=True))
    assert all(v.grad is None for v in parameters)
    assert [topk("annealed", k) for k in (0, 383, 384, 767, 768, 1023, 1024)] == [32, 32, 16, 16, 8, 8, 4]
    return {"branch_output_bitwise": True, "bank_parameter_gradients_bitwise": True,
            "live_query_gradient_norm": float(gradient[0].norm()), "detached_query_gradient_absent": True}


def freeze(work):
    work.mkdir(parents=True, exist_ok=True)
    parent = ROOT / "results/general_benchmarks_evidence_loss/ld-mixed-sparse-warmup-manifest.json"
    write_json(work / "manifest.json", {
        "protocol": PROTOCOL, "parents": {"first_factorial_manifest_sha256": file_hash(parent)},
        "sources": {p: file_hash(ROOT / p) for p in dict.fromkeys((*SOURCE, *EXTRA_SOURCES))},
        "seeds": SEEDS, "arms": SPECS, "budget": {"steps": STEPS, "labels": STEP_BATCH * STEPS, "width": WIDTH},
        "panel_size": PANEL, "test_hashes": panel_inputs()[0], "train_split": 7883,
        "inference_top_k": 4, "dtype": "FP32 with highest matmul precision",
        "fixture": fixture(), "gates": {
            "primary_lr_replication": "top-four held-out width-48 association accuracy annealed-3 minus annealed-1",
            "primary_minimum": MIN_ACCURACY, "favorable_seed_minimum": 4,
            "causal_utility": "incremental support-clamp NLL penalty annealed-3 minus annealed-1",
            "causal_minimum": MIN_UTILITY, "paired_lower_bound": 0.,
        },
        "scope": "matched four-skill sinusoidal decoder; larger-bank-rate intervention and removal of its query-to-backbone gradient",
    })


def vectors(parameters):
    return torch.cat([p.detach().flatten() for p in parameters])


def trace_update(layer, groups, before):
    keys = (layer.keys.grad != 0).any(dim=1)
    values = (layer.experts.values.grad != 0).any(dim=1)
    return {"key_gradient_rows": int(keys.sum()), "value_gradient_rows": int(values.sum()),
            "gate": float(layer.gate.scale.detach()), "gate_gradient": float(layer.gate.logit.grad),
            "group_update_l2": [float((vectors(group["params"])-snapshot).norm())
                                for group, snapshot in zip(groups, before, strict=True)]}


def run(work, seed, arm, smoke=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    lock_path = work / "manifest.json"
    lock = read(lock_path)
    assert lock["protocol"] == PROTOCOL and all(file_hash(ROOT / p) == pin for p, pin in lock["sources"].items())
    device = torch.device("cpu" if smoke else "cuda")
    if not smoke:
        assert torch.cuda.get_device_name() == "NVIDIA L4"
    steps = 4 if smoke else STEPS
    raw = generate(seed, lock["train_split"], steps * STEP_BATCH // len(TASKS), WIDTH)
    train_hashes = {t: bundle_hash(*r) for t, r in zip(TASKS, raw, strict=True)}
    prepared = (torch.as_tensor(np.stack([
        r[i].reshape(steps, STEP_BATCH // len(TASKS), *r[i].shape[1:]) for r in raw
    ], axis=1).reshape(steps, STEP_BATCH, *raw[0][i].shape[1:]), dtype=torch.long, device=device) for i in (0, 1))
    x, y = prepared
    pins, panel = panel_inputs(device, 64 if smoke else PANEL)
    assert pins == lock["test_hashes"]
    route, multiplier, detached = SPECS[arm]
    net = model(seed, "K1", device)
    groups = group(net, multiplier)
    opt = torch.optim.AdamW(groups, weight_decay=.01, fused=not smoke)
    measurements = {}
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    if not smoke:
        torch.cuda.reset_peak_memory_stats()
    sync()
    start = perf_counter()
    training_seconds = 0.
    with ExitStack() as hooks:
        if detached:
            for layer in net.memory_layers:
                hooks.enter_context(layer.register_forward_pre_hook(detach_query))
        for step in range(steps):
            k = topk(route, step)
            for layer in net.memory_layers:
                layer.router.top_k = k
            opt.zero_grad(set_to_none=True)
            cross_entropy(net(x[step])[:, -1, :OPTIONS], y[step]).backward()
            if step + 1 not in AGES:
                opt.step()
                continue
            sync()
            training_seconds += perf_counter() - start
            before = [vectors(group["params"]) for group in groups]
            sync()
            update_started = perf_counter()
            opt.step()
            sync()
            training_seconds += perf_counter() - update_started
            update = trace_update(net.memory_layers[0], groups, before)
            next_layer = net.memory_layers[1]
            update["second_layer"] = {"key_gradient_rows": int((next_layer.keys.grad != 0).any(1).sum()),
                                      "value_gradient_rows": int((next_layer.experts.values.grad != 0).any(1).sum()),
                                      "gate": float(next_layer.gate.scale.detach()),
                                      "gate_gradient": float(next_layer.gate.logit.grad)}
            measurements[str(step+1)] = {"top_k": k, **update}
            start = perf_counter()
        sync()
        training_seconds += perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if not smoke else None
    for layer in net.memory_layers:
        layer.router.top_k = 4
    native = measure(net, panel, True)
    with turn_off(net):
        clamped = measure(net, panel, True)
    write_json(work / f"{'smoke-' if smoke else ''}ld-warmup-rep-{arm}-{seed}.json", {
        "protocol": PROTOCOL, "manifest_sha256": file_hash(lock_path), "seed": seed, "arm": arm,
        "steps": steps, "labels": steps * STEP_BATCH, "train_hashes": train_hashes, "test_hashes": pins,
        "gpu": torch.cuda.get_device_name() if not smoke else None, "train_seconds": training_seconds,
        "instrumented_train_peak_bytes": peak, "trace": measurements, "native": native, "clamped": clamped,
    })


def summarize(work, output):
    lock_path = work / "manifest.json"
    lock, signature = read(lock_path), file_hash(lock_path)
    assert lock["protocol"] == PROTOCOL and lock["seeds"] == list(SEEDS)
    rows, hashes = {}, {}
    for seed in SEEDS:
        matched = None
        for arm in SPECS:
            p = work / f"ld-warmup-rep-{arm}-{seed}.json"
            r = read(p)
            assert (r["protocol"], r["manifest_sha256"], r["seed"], r["arm"]) == (PROTOCOL, signature, seed, arm)
            assert r["labels"] == STEPS * STEP_BATCH and r["steps"] == STEPS
            assert r["gpu"] == "NVIDIA L4" and r["test_hashes"] == lock["test_hashes"]
            matched = r["train_hashes"] if matched is None else matched
            assert matched == r["train_hashes"] and set(r["trace"]) == set(map(str, AGES))
            rows[seed, arm], hashes[p.stem] = r, file_hash(p)

    def outcome(arm, mode, width, task, key):
        value = np.asarray([rows[s, arm][mode][str(width)][task][key] for s in SEEDS], dtype=np.float64)
        assert value.shape == (len(SEEDS), PANEL)
        return value

    def compare(width, task, key):
        native, clamp = ({arm: outcome(arm, mode, width, task, key) for arm in SPECS}
                         for mode in ("native", "clamped"))
        utility = {a: clamp[a] - native[a] if key == "loss" else native[a] - clamp[a] for a in SPECS}
        contrasts = {"annealed_lr3_minus_lr1": native["annealed-3"] - native["annealed-1"],
                     "static_lr3_minus_lr1": native["static-3"] - native["static-1"],
                     "annealed_minus_static_at_lr3": native["annealed-3"] - native["static-3"],
                     "detach_query_minus_native": native["annealed-3-detached"] - native["annealed-3"],
                     "annealed_lr3_minus_lr1_at_clamp": clamp["annealed-3"] - clamp["annealed-1"],
                     "annealed_lr3_minus_lr1_utility": utility["annealed-3"] - utility["annealed-1"]}
        return {"means": {a: {"native": float(native[a].mean()), "clamped": float(clamp[a].mean())} for a in SPECS},
                "comparisons": {k: paired_intervals(v, 1032157) for k, v in contrasts.items()}}

    results = {str(w): {t: {key: compare(w, t, key) for key in ("right", "loss")} for t in TASKS} for w in WIDTHS}
    association = results["48"]["association"]
    replication = association["right"]["comparisons"]["annealed_lr3_minus_lr1"]
    utility = association["loss"]["comparisons"]["annealed_lr3_minus_lr1_utility"]

    def passed(record, minimum):
        return (record["delta"] >= minimum and record["paired_seed_and_episode_interval"][0] > 0
                and sum(value > 0 for value in record["per_seed"]) >= 4)

    write_json(output, {"protocol": PROTOCOL + "-summary", "manifest_sha256": signature, "raw_sha256": hashes,
                        "results": results, "primary": replication, "causal_utility": utility,
                        "gates_passed": {"primary": passed(replication, MIN_ACCURACY),
                                         "causal_utility": passed(utility, MIN_UTILITY)},
                        "train_timing": {a: [rows[s, a]["train_seconds"] for s in SEEDS] for a in SPECS}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "smoke", "run", "summary"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--arm", choices=SPECS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.work)
    elif args.phase == "summary":
        summarize(args.work, args.output)
    else:
        run(args.work, args.seed, args.arm, args.phase == "smoke")
