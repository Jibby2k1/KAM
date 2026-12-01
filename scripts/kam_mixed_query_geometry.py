#!/usr/bin/env python3
"""Fit matched nonlinear Q/K and normalization controls in the persistent bank."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from kam.data.markov_induction import posterior_predictive
from kam.memory.routers import ExactTopKRouter
from kam.transformer.decoder import ModernDecoder
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import ALPHA, D, LAYERS, OPTIONS, PANEL, STEP_BATCH, STEPS, TASKS, WIDTH, bundle_hash, file_hash, generate, measure, model
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld05-mixed-query-geometry-v1"
SEEDS = (761043, 761057, 761063)
MAPS = tuple(product(("affine", "silu"), repeat=2))
KERNELS = ("dot-raw", "dot-unit", "radial-raw")
WIDTHS = (48, 80)
ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("scripts/kam_mixed_query_geometry.py", "scripts/kam_mixed_capability_acquisition.py",
           "kam/memory/sparse_kam.py", "kam/memory/routers.py", "kam/transformer/decoder.py")
BOOTSTRAP_THRESHOLD = .03


def slopes(x):
    s = x.sigmoid()
    return 2 * s * (1 + x * (1 - s))


class GeometryRouter(nn.Module):
    def __init__(self, q_kind, k_kind, kernel):
        super().__init__()
        self.maps = nn.ModuleList([nn.Linear(D, D), nn.Linear(D, D)])
        with torch.no_grad():
            for m in self.maps:
                m.weight.copy_(torch.eye(D))
                m.bias.zero_()
        self.styles = (q_kind, k_kind)
        self.kernel = kernel
        self.base = ExactTopKRouter(top_k=4, metric="negative_l2" if kernel == "radial-raw" else "dot",
                                    temperature=2. if kernel == "radial-raw" else 1.)
        self.tangent_centers = None

    def project(self, values, index):
        h = self.maps[index](values)
        if self.styles[index] == "silu":
            if self.tangent_centers is None:
                h = 2 * F.silu(h)
            else:
                c = self.tangent_centers[index]
                h = 2 * F.silu(c) + slopes(c) * (h - c)
        if self.kernel == "dot-unit":
            h = F.normalize(h, dim=-1)
            if index == 0:
                h = h * (D ** .5)
        return h

    def forward(self, query, keys):
        return self.base(self.project(query, 0), self.project(keys, 1))


def build(seed, kernel, q_kind, k_kind, device):
    if kernel != "dense-reference":
        decoder = model(seed, "K1", "cpu")
        for layer in decoder.memory_layers:
            layer.router = GeometryRouter(q_kind, k_kind, kernel)
        return decoder.to(device)
    base = model(seed, "T0", "cpu")
    bank = model(seed, "K1", "cpu")
    extra = sum(p.numel() for p in bank.parameters()) - sum(p.numel() for p in base.parameters())
    width = base.config.d_ff + round((extra / LAYERS + 2 * D * (D + 1)) / (3 * D + 2))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        wide = ModernDecoder(replace(base.config, d_ff=width))
    common = {name: p for name, p in base.state_dict().items() if p.shape == wide.state_dict()[name].shape}
    wide.load_state_dict(common, strict=False)
    return wide.to(device)


def jacobian(layer, samples, index):
    linear = layer.maps[index]
    pre = linear(samples)
    use_silu = layer.styles[index] == "silu"
    values = 2 * F.silu(pre) if use_silu else pre
    d = slopes(pre) if use_silu else torch.ones_like(pre)
    j = d[..., :, None] * linear.weight
    if layer.kernel == "dot-unit":
        n = values.norm(dim=-1, keepdim=True)
        assert bool((n > 1e-12).all())
        u = values / n
        j = (j - u[..., :, None] * (u[..., None, :] @ j)) / n[..., None]
        if index == 0:
            j *= D ** .5
    return j


def fixtures():
    g = torch.Generator().manual_seed(761101)
    q = F.normalize(torch.randn(8, D, dtype=torch.float64, generator=g), dim=-1)
    k = F.normalize(torch.randn(32, D, dtype=torch.float64, generator=g), dim=-1)
    dot = q @ k.T
    radial = -((q[:, None] - k[None, :]).square().sum(-1)) / 2
    torch.testing.assert_close(radial, dot - 1, rtol=1e-12, atol=1e-12)
    assert torch.equal(radial.topk(4).indices, dot.topk(4).indices)
    for kernel, styles, i in product(KERNELS, MAPS, (0, 1)):
        router = GeometryRouter(*styles, kernel).double()
        vector = q[0]
        exact = torch.autograd.functional.jacobian(lambda x: router.project(x, i), vector)
        torch.testing.assert_close(jacobian(router, vector, i), exact, rtol=1e-10, atol=1e-10)
    counts = [sum(p.numel() for p in build(SEEDS[0], kernel, "affine", "affine", "cpu").parameters())
              for kernel in (*KERNELS, "dense-reference")]
    assert len(set(counts[:3])) == 1 and abs(counts[0] - counts[-1]) / counts[0] < .005
    return counts


def heldout(name, width, device=None):
    panel_seed, split = {"development": (761227, 487), "test": (761249, 509)}[name]
    cases = generate(panel_seed, split, PANEL, width)
    pins = {t: bundle_hash(*c) for t, c in zip(TASKS, cases, strict=True)}
    if device is None:
        return pins, None
    oracle = posterior_predictive(cases[0][0][:, 1:].astype(np.int64), np.full((OPTIONS, OPTIONS), ALPHA))[:, -1]
    pairs = [(torch.as_tensor(x, dtype=torch.long, device=device), y) for x, y in cases]
    return pins, (pairs, oracle)


def freeze(work):
    counts = fixtures()
    work.mkdir(parents=True, exist_ok=True)
    write_json(work/"manifest.json", {
        "protocol": PROTOCOL, "source_sha256": {name: file_hash(ROOT/name) for name in SOURCES},
        "seeds": SEEDS, "key_query_activations": MAPS, "kernels": KERNELS, "widths": WIDTHS,
        "reference_parameters": counts[-1], "bank_parameters": counts[0],
        "train_steps": STEPS, "train_temperature": 1., "frozen_temperature_perturbations": [.5, 2.],
        "ast_fixture": "unit dot and half squared distance differ only by a common constant",
        "analytic_jacobian_verified_to_autodiff": True,
        "panel": {name: {str(w): heldout(name, w)[0] for w in WIDTHS} for name in ("development", "test")},
        "primary": "silu/silu minus affine/affine on width-48 association with unit-dot routing",
        "primary_margin": BOOTSTRAP_THRESHOLD,
    })


@torch.no_grad()
def observe(net, panel):
    q_captures = [[] for _ in net.memory_layers]
    handles = []
    for i, layer in enumerate(net.memory_layers):
        def tap(_, args, i=i):
            q_captures[i].append(args[0].reshape(-1, WIDTH, D)[:, -1].detach())
        handles.append(layer.router.register_forward_pre_hook(tap))
    try:
        for tokens, _ in panel[0]:
            net(tokens[:16])
    finally:
        for h in handles:
            h.remove()
    sides, centers = [], []
    for layer, items in zip(net.memory_layers, q_captures, strict=True):
        router = layer.router
        q = torch.cat(items)
        k = layer.keys.detach()
        summaries = []
        for index, v in enumerate((q, k)):
            J = jacobian(router, v, index)
            singular = torch.linalg.svdvals(J.double().cpu())
            distribution = singular.square() / singular.square().sum(-1, keepdim=True)
            entropy = -(distribution * distribution.clamp_min(1e-30).log()).sum(-1)
            norms = router.project(v, index).norm(dim=-1)
            summaries.append({
                "mean_spectral_norm": float(singular[:, 0].mean()),
                "mean_frobenius_norm": float(singular.square().sum(-1).sqrt().mean()),
                "mean_effective_rank": float(entropy.exp().mean()),
                "mapped_vector_norm_mean": float(norms.mean()),
                "mapped_vector_norm_std": float(norms.std()),
                "jacobian_distinct_points": len(v),
            })
        centers.append(tuple(router.maps[i](v).mean(0) for i, v in enumerate((q, k))))
        sides.append({"query": summaries[0], "key": summaries[1]})
    return sides, centers


def fit_one(work, plan, seed, kernel, q_kind, k_kind, device, data, val, test, smoke):
    name = f"{q_kind}-{k_kind}-{kernel}" if kernel != "dense-reference" else kernel
    net = build(seed, kernel, q_kind, k_kind, device)
    count = sum(p.numel() for p in net.parameters())
    assert count == plan["reference_parameters" if kernel == "dense-reference" else "bank_parameters"]
    x, y = data
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),
                            lr=.001, weight_decay=.01, fused=not smoke)
    before = observe(net, val)[0] if net.memory_layers else []
    if not smoke:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for inputs, labels in zip(x, y, strict=True):
        opt.zero_grad(set_to_none=True)
        score = net(inputs)[:, -1, :OPTIONS]
        loss = F.cross_entropy(score, labels)
        loss.backward()
        opt.step()
    if not smoke:
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if not smoke else 0
    studied = work/(("smoke-" if smoke else "") + f"{seed}-{name}")
    studied.mkdir(parents=True, exist_ok=True)
    snapshot = studied/"final.pt"
    pending = snapshot.with_suffix(".pending")
    torch.save({"model": net.state_dict(), "optimizer": opt.state_dict(),
                "manifest_sha256": file_hash(work/"manifest.json")}, pending)
    pending.replace(snapshot)
    normal = measure(net, test, True)
    result = {
        "case": name, "kernel": kernel, "query": q_kind, "key": k_kind,
        "parameter_count": count, "train_seconds": elapsed, "checkpoint_sha256": file_hash(snapshot),
        "native": normal, "initial_jacobians": before,
        "training_peak_gpu_bytes": peak,
    }
    if net.memory_layers:
        routers = [m.router for m in net.memory_layers]
        after, centers = observe(net, val)
        result["final_jacobians"] = after
        swaps = {}
        for factor in plan["frozen_temperature_perturbations"]:
            for router in routers:
                router.base.temperature = factor * (2. if kernel == "radial-raw" else 1.)
            swaps[str(factor)] = measure(net, test, False)
        for router, c in zip(routers, centers, strict=True):
            router.base.temperature = 2. if kernel == "radial-raw" else 1.
            router.tangent_centers = c
        tangent = measure(net, test, False)
        result["temperature_replay"] = swaps
        result["tangent_replay"] = tangent
        if q_kind == k_kind == "affine":
            assert all(tangent[w][t]["accuracy"] == normal[w][t]["accuracy"]
                       and abs(tangent[w][t]["nll"] - normal[w][t]["nll"]) < 1e-6
                       for w in tangent for t in TASKS)
    return result


def run(work, seed, kernel, smoke=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    f = work/"manifest.json"
    plan = read(f)
    assert plan["protocol"] == PROTOCOL
    assert all(file_hash(ROOT/p) == h for p, h in plan["source_sha256"].items())
    device = torch.device("cpu" if smoke else "cuda")
    n = 3 if smoke else STEPS
    cases = generate(seed, 401, n * STEP_BATCH // len(TASKS), WIDTH)
    pins = {t: bundle_hash(*c) for t, c in zip(TASKS, cases, strict=True)}
    fit = tuple(torch.as_tensor(np.stack([
        c[i].reshape(n, STEP_BATCH//len(TASKS), *c[i].shape[1:]) for c in cases], axis=1).reshape(
            n, STEP_BATCH, *cases[0][i].shape[1:]), dtype=torch.long, device=device) for i in (0, 1))
    val_pins, val = heldout("development", WIDTH, device)
    assert val_pins == plan["panel"]["development"][str(WIDTH)]
    test = {}
    for w in WIDTHS:
        samples, test[w] = heldout("test", w, device)
        assert samples == plan["panel"]["test"][str(w)]
    paired = (("affine", "affine"),) if kernel == "dense-reference" else MAPS
    if smoke:
        paired = paired[-1:]
    results = [fit_one(work, plan, seed, kernel, q, k, device, fit, val, test, smoke) for q, k in paired]
    write_json(work/(("smoke-" if smoke else "") + f"{seed}-{kernel}.json"), {
        "protocol": PROTOCOL, "manifest_sha256": file_hash(f), "seed": seed, "kernel": kernel,
        "steps": n, "labels": n * STEP_BATCH, "train_data_sha256": pins,
        "gpu": torch.cuda.get_device_name() if not smoke else None, "runs": results,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("freeze", "run", "smoke"))
    ap.add_argument("work", type=Path)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--kernel", choices=(*KERNELS, "dense-reference"))
    a = ap.parse_args()
    if a.phase == "freeze":
        freeze(a.work)
    else:
        run(a.work, a.seed, a.kernel, a.phase == "smoke")
