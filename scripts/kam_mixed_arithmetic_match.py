#!/usr/bin/env python3
"""Re-evaluate the mixed-skill bank at matched estimated training arithmetic."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from kam.data.markov_induction import posterior_predictive
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import ALPHA, OPTIONS, PANEL, SEEDS, STEP_BATCH, STEPS, TASKS, WIDTH, bundle_hash, file_hash, generate, measure, model
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld00-mixed-arithmetic-match-v1"
ROOT = Path(__file__).resolve().parents[1]
ARMS = ("T1", "K1")
WIDTHS = (48, 80)
SOURCES = ("scripts/kam_mixed_arithmetic_match.py", "scripts/kam_mixed_capability_acquisition.py",
           "kam/transformer/decoder.py", "kam/transformer/layers.py", "kam/memory/sparse_kam.py",
           "kam/memory/experts.py", "kam/memory/routers.py")


def counts(net, seq, batch, causal):
    config = net.config
    d, n = config.d_model, config.n_layers
    ff = config.feedforward_dim
    tokens = batch * seq
    pairs = batch * (seq * (seq + 1) // 2 if causal else seq * seq)
    terms = {
        "attention_projections": tokens * 4 * d * d * n,
        "attention_pair_products": pairs * 2 * d * n,
        "feedforward_projections": tokens * 3 * d * ff * n,
        "output_projection": tokens * d * config.vocab_size,
        "bank_route_scores": sum(tokens * d * m.config.num_supports for m in net.memory_layers),
        "bank_value_contraction": sum(tokens * d * m.config.top_k for m in net.memory_layers),
    }
    # All inputs to these products are differentiable in the two compared arms.
    # Multiply-accumulate contributes two FLOPs; backward contracts both sides.
    return {"forward_macs": terms, "estimated_train_flops": sum(terms.values()) * 6}


def material(device=None):
    values, raw = {},{}
    for width in WIDTHS:
        cases = generate(772279, 1337, PANEL, width)
        raw[str(width)] = {task: bundle_hash(*c) for task, c in zip(TASKS, cases, strict=True)}
        if device is not None:
            oracle = posterior_predictive(cases[0][0][:, 1:].astype(np.int64),
                                           np.full((OPTIONS, OPTIONS), ALPHA))[:, -1]
            values[width] = ([(torch.as_tensor(x, dtype=torch.long, device=device), y) for x,y in cases], oracle)
    return raw, values


def freeze(work, parent):
    p = parent/"manifest.json"
    parent_manifest = read(p)
    nets = {arm: model(SEEDS[0], arm, "cpu") for arm in ARMS}
    models = {"causal_triangle": {arm: counts(net, WIDTH, STEP_BATCH, True) for arm,net in nets.items()},
              "full_pairs_sensitivity": {arm: counts(net, WIDTH, STEP_BATCH, False) for arm,net in nets.items()}}
    bank, dense = (models["causal_triangle"][a]["estimated_train_flops"] for a in ("K1", "T1"))
    updates = round(bank*STEPS/dense)
    assert 0 < updates < STEPS
    pins = {f"{arm}-{seed}": file_hash(parent/f"{arm}-{seed}"/"outcome.json")
            for seed in SEEDS for arm in ARMS}
    for seed in SEEDS:
        assert all(read(parent/f"{arm}-{seed}"/"outcome.json")["manifest_sha256"] == file_hash(p) for arm in ARMS)
    target, _ = material()
    historical = {v for stages in parent_manifest["heldout_hashes"].values()
                  for panels in stages.values() for v in panels.values()}
    assert not historical.intersection(v for panels in target.values() for v in panels.values())
    work.mkdir(parents=True, exist_ok=True)
    write_json(work/"manifest.json", {
        "protocol": PROTOCOL, "source_sha256": {x: file_hash(ROOT/x) for x in SOURCES},
        "parent_sha256": file_hash(p), "source_receipts": pins, "test_sha256": target,
        "per_update_accounting": models, "estimated_t1_equal_flops_steps": updates,
        "matched_k1_steps": STEPS, "paired_seeds": SEEDS, "token_batch": STEP_BATCH,
        "excludes": ["routing comparisons and gathers", "activation and normalization", "optimizer",
                     "embeddings and memory movement", "padding and kernel implementation overhead"],
        "primary": "fresh 80-token association, K1 full minus T1 at matched estimated arithmetic",
    })


def run(work, parent, seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    p = work/"manifest.json"
    schedule = read(p)
    assert schedule["protocol"] == PROTOCOL and file_hash(parent/"manifest.json") == schedule["parent_sha256"]
    assert all(file_hash(ROOT/key) == h for key, h in schedule["source_sha256"].items())
    device = torch.device("cuda")
    pins, panel = material(device)
    assert pins == schedule["test_sha256"]
    fit = generate(seed, 701, STEPS * STEP_BATCH//len(TASKS), WIDTH)
    labels = {t: bundle_hash(*part) for t,part in zip(TASKS,fit,strict=True)}
    shaped = tuple(torch.as_tensor(np.stack([
        c[i].reshape(STEPS,STEP_BATCH//len(TASKS),*c[i].shape[1:]) for c in fit],axis=1).reshape(
            STEPS,STEP_BATCH,*fit[0][i].shape[1:]), device=device,dtype=torch.long) for i in (0,1))
    outcomes = {}
    for arm in ARMS:
        model_path = parent/f"{arm}-{seed}"
        receipt = model_path/"outcome.json"
        r = read(receipt)
        assert file_hash(receipt) == schedule["source_receipts"][model_path.name]
        assert r["train_sample_sha256"] == labels
        original = model_path/f"{STEPS}.pt"
        assert file_hash(original) == r["trace"][str(STEPS)]["checkpoint_sha256"]
        net = model(seed,arm,device)
        net.load_state_dict(torch.load(original,map_location="cpu",weights_only=True)["model"])
        outcomes[arm+"-full"] = {"test": measure(net,panel,True), "steps": STEPS,
                                  "training_seconds": r["trace"][str(STEPS)]["train_seconds"]}
    control = model(seed,"T1",device)
    parent_zero = parent/f"T1-{seed}"/"0.pt"
    assert file_hash(parent_zero) == read(parent/f"T1-{seed}"/"outcome.json")["trace"]["0"]["checkpoint_sha256"]
    states = torch.load(parent_zero,map_location="cpu",weights_only=True)
    assert all(torch.equal(v.cpu(),states["model"][k]) for k,v in control.state_dict().items())
    opt = torch.optim.AdamW(control.parameters(),lr=.001,weight_decay=.01,fused=True)
    steps = schedule["estimated_t1_equal_flops_steps"]
    torch.cuda.synchronize()
    start = perf_counter()
    x,y = shaped
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = control(x[i])[:,-1,:OPTIONS]
        loss = cross_entropy(logits,y[i])
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    clock = perf_counter() - start
    checkpoint = work/f"t1-arithmetic-{seed}.pt"
    pending = checkpoint.with_suffix(".pending")
    torch.save({"model": control.state_dict(), "optimizer": opt.state_dict(), "steps": steps,
                "manifest_sha256": file_hash(p)}, pending)
    pending.replace(checkpoint)
    outcomes["T1-arithmetic-matched"] = {"test": measure(control,panel,True), "steps": steps,
                                          "training_seconds": clock,"checkpoint_sha256":file_hash(checkpoint)}
    write_json(work/f"ld-arithmetic-{seed}.json", {
        "protocol": PROTOCOL, "manifest_sha256": file_hash(p), "seed": seed,
        "gpu": torch.cuda.get_device_name(), "test": outcomes, "training_input_match": labels,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "run"))
    p.add_argument("work", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    a = p.parse_args()
    if a.phase == "freeze":
        freeze(a.work,a.parent)
    else:
        run(a.work,a.parent,a.seed)
