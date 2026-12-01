#!/usr/bin/env python3
"""Measure fixed-checkpoint minibatch gradient variation on paired fresh draws."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import (
    OPTIONS, PROTOCOL as FIT_PROTOCOL, ROOT, SEEDS, STEP_BATCH, TASKS, WIDTH,
    bundle_hash, file_hash, generate, model,
)
from kam_mixed_optimizer import module_groups
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld10-mixed-gradient-noise-v1"
AGES = (0, 1024, 4096)
ARMS = ("K1", "T1")
BATCHES = 32
PANEL_SEED = 876649


def panel():
    count = STEP_BATCH // len(TASKS)
    raw = generate(PANEL_SEED, 5107, BATCHES * count, WIDTH)
    pairs = tuple(torch.as_tensor(np.stack([
        p[i].reshape(BATCHES, count, *p[i].shape[1:]) for p in raw
    ], axis=1).reshape(BATCHES, STEP_BATCH, *raw[0][i].shape[1:]), dtype=torch.long) for i in (0, 1))
    return pairs, {task: bundle_hash(*v) for task, v in zip(TASKS, raw, strict=True)}


def moments(gradients):
    count = len(gradients)
    assert count > 1 and torch.isfinite(gradients).all()
    mean = gradients.mean(dim=0)
    squared_mean = mean.square().sum()
    noise = (gradients-mean).square().sum() / (count-1)
    signal = squared_mean - noise/count
    gram = gradients @ gradients.T
    off_diagonal = (gram.sum()-gram.trace()) / (count*(count-1))
    torch.testing.assert_close(signal, off_diagonal, rtol=1e-9, atol=1e-14)
    return {
        "mean_norm": float(squared_mean.sqrt()), "noise_trace": float(noise),
        "squared_signal_unbiased": float(signal),
        "noise_to_signal": float(noise/signal) if signal > 0 else None,
    }


def capture_routes(net, stores):
    def hooks(layer):
        def capture(module, inputs, route):
            q, keys, *_ = inputs
            assert module.metric == "dot"
            with torch.no_grad():
                score = (q.detach() @ keys.detach().T).topk(module.top_k+1).values
                stores[layer]["gaps"].append(score[:, -2]-score[:, -1])
                stores[layer]["indices"].append(route.indices.detach().sort(dim=-1).values)
        return capture

    return [bank.router.register_forward_hook(hooks(i)) for i, bank in enumerate(net.memory_layers)]


def summarize_routes(net, stores, prior):
    rows, current = [], []
    for layer, (bank, record) in enumerate(zip(net.memory_layers, stores, strict=True)):
        gaps, ids = torch.cat(record["gaps"]), torch.cat(record["indices"])
        current.append(ids)
        rows.append({
            "effective_gate": float(bank.gate.scale.detach()),
            "routed_token_rows": len(ids), "support_use_count": len(torch.unique(ids)),
            "median_kth_gap": float(gaps.median()),
            "fraction_kth_gap_under_1e_4": float((gaps < 1e-4).double().mean()),
            "fraction_changed_set_from_previous_age": None if prior is None else
                float((ids != prior[layer]).any(dim=-1).double().mean()),
        })
    return rows, current


def measure(net, batch, prior):
    groups = module_groups(net)
    stores = [{"indices": [], "gaps": []} for _ in net.memory_layers]
    handles = capture_routes(net, stores)
    history = {key: [] for key in groups}
    score_norm, mean_nll = [], []
    try:
        for x, y in zip(*batch, strict=True):
            net.zero_grad(set_to_none=True)
            logits = net(x)[:, -1, :OPTIONS]
            loss = cross_entropy(logits, y)
            loss.backward()
            z = logits.detach().double()
            score_norm.append(float((z-z.mean(dim=-1, keepdim=True)).square().mean().sqrt()))
            mean_nll.append(float(loss.detach()))
            for group, parameters in groups.items():
                assert all(p.grad is not None for p in parameters)
                history[group].append(torch.cat([p.grad.detach().flatten().double() for p in parameters]))
    finally:
        for handle in handles:
            handle.remove()
    results = {}
    for group, gradients in history.items():
        rows = torch.stack(gradients)
        n = len(rows)//2
        results[group] = {"parameter_count": rows.shape[-1], "full": moments(rows),
                          "disjoint_halves": [moments(rows[:n]), moments(rows[n:])]}
    routing, current = summarize_routes(net, stores, prior)
    return {"mean_nll": float(np.mean(mean_nll)), "centered_logit_rms": float(np.mean(score_norm)),
            "groups": results, "routing": routing}, current


def run(work, output):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    manifest = work/"manifest.json"
    pin = read(manifest)
    signature = file_hash(manifest)
    assert pin["protocol"] == FIT_PROTOCOL and pin["seeds"] == list(SEEDS)
    assert all(file_hash(ROOT/p) == h for p,h in pin["sources"].items())
    batch, hashes = panel()
    accounted = {hash_ for category in pin["heldout_hashes"].values() for width in category.values()
                 for hash_ in width.values()}
    assert not accounted.intersection(hashes.values())
    receipt_hashes, results = {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            name = f"{arm}-{seed}"
            folder = work/name
            receipt = work/f"ld-acquisition-{name}.json"
            assert file_hash(folder/"outcome.json") == file_hash(receipt)
            r = read(receipt)
            assert (r["arm"], r["seed"], r["manifest_sha256"]) == (arm, seed, signature)
            assert not set(hashes.values()).intersection(r["train_sample_sha256"].values())
            receipt_hashes[receipt.stem] = file_hash(receipt)
            net = model(seed, arm, "cpu").eval()
            prior = None
            curves = {}
            for age in AGES:
                ckpt = folder/f"{age}.pt"
                checkpoint_hash = file_hash(ckpt)
                assert checkpoint_hash == r["trace"][str(age)]["checkpoint_sha256"]
                state = torch.load(ckpt, map_location="cpu", weights_only=True)
                assert (state["step"], state["manifest_sha256"]) == (age, signature)
                net.load_state_dict(state["model"])
                values, prior = measure(net, batch, prior)
                curves[str(age)] = {"checkpoint_sha256": checkpoint_hash, **values}
            results[name] = curves
    write_json(output, {
        "protocol": PROTOCOL, "source_sha256": file_hash(Path(__file__)), "raw_sha256": receipt_hashes,
        "checkpoint_manifest_sha256": signature, "panel_seed": PANEL_SEED, "panel_sha256": hashes,
        "batch_count": BATCHES, "batch_size": STEP_BATCH, "training_seed_count": len(SEEDS),
        "fit_position_encoding": pin["position"], "width": WIDTH, "ages": AGES, "results": results,
        "method": "IID stratified synthetic minibatches at fixed weights; covariance trace and bias-corrected squared mean gradient.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.work, args.output)
