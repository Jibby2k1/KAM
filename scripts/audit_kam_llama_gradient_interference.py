#!/usr/bin/env python3
"""Measure proposed and realized cross-domain effects from cloned AdamW states."""

import argparse
from copy import deepcopy
from itertools import combinations, product
from pathlib import Path

import numpy as np

from audit_kam_llama_learning_dynamics import CONTEXT, DATASETS, TARGET
from audit_kam_natural_data import digest
from eval_kam_wikitext_full import DEVICE
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld09-llama-gradient-interference-v1"
ARMS = ("kam", "dot")
AGES = (16, 64, 256)
FIT_N = 8
TEST_N = 12
MIN_GAIN = .001
PAIRS = tuple((a, b) for a, b in product(DATASETS, repeat=2) if a != b)


def freeze(work, parent, layers, root):
    f = parent / "llama-trajectory-manifest.json"
    q = layers / "llama-layer-support-manifest.json"
    prior, layer = read(f), read(q)
    assert layer["parent_sha256"] == digest(f)
    pins = {}
    for seed, arm in product(SEEDS, ARMS):
        key = f"{seed}-{arm}"
        receipt = parent / f"llama-trajectory-{key}.json"
        result = read(receipt)
        assert result["manifest_sha256"] == digest(f)
        pins[key] = {"receipt_sha256": digest(receipt),
                     "snapshots": {str(a): result["observation"]["points"][str(a)]["snapshot_sha256"] for a in AGES}}
    rng = np.random.default_rng(574403)
    windows = {split: {} for split in ("validation", "test")}
    for split, panel in windows.items():
        for domain in DATASETS:
            old = prior["test_geometries"][split][domain]
            used = set(old["positions"])
            if split == "test":
                used.update(layer["test"][domain]["positions"])
            path = root / f"{domain}-{split}.u32"
            assert digest(path) == old["token_sha256"]
            start, size = (32768, TEST_N) if split == "test" else (0, FIT_N)
            length = CONTEXT + 1
            allowed = [i for i in range(start, path.stat().st_size // 4 - length + 1, length)
                       if all(abs(i - taken) >= length for taken in used)]
            if len(allowed) < size:
                raise ValueError(f"Only {len(allowed)} fresh {split} windows for {domain}, need {size}")
            ids = sorted(rng.choice(allowed, size=size, replace=False).tolist())
            panel[domain] = {"offsets": ids, "source_sha256": digest(path)}
    write_json(work / "llama-gradient-interference-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "trajectory_sha256": digest(f),
        "layer_audit_sha256": digest(q), "windows": windows, "checkpoint_pins": pins, "ages": AGES,
        "context": CONTEXT, "fit_windows": FIT_N, "test_windows": TEST_N, "test_targets": TARGET,
        "primary_reduction_in_positive_off_diagonal_nll": MIN_GAIN,
    })


def scalar_product(a, b):
    return float(sum((x * y).sum(dtype=x.dtype) for x, y in zip(a, b, strict=True)))


def cosine(a, b):
    ab = scalar_product(a, b)
    denom = (scalar_product(a, a) * scalar_product(b, b)) ** .5
    return {"dot": ab, "cosine": ab / denom if denom else None}


def overlap(a, b):
    import torch
    sums = float(a.sum()), float(b.sum())
    if min(sums) == 0:
        return None
    return float(torch.minimum(a / sums[0], b / sums[1]).sum())


def optimizer_step(stack, artifact, gradient):
    import torch

    stack.modules.load_state_dict(artifact["adapter"])
    params = tuple(stack.modules.parameters())
    adam = torch.optim.AdamW(params, fused=True)
    adam.load_state_dict(deepcopy(artifact["optimizer"]))
    before = tuple(p.detach().clone() for p in params)
    for p, g in zip(params, gradient, strict=True):
        p.grad = g.to(dtype=p.dtype, copy=True)
    clip = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    adam.step()
    movement = tuple(p.detach().float() - q.float() for p, q in zip(params, before, strict=True))
    return movement, float(clip), float(adam.param_groups[0]["lr"])


def run(work, parent, root, seed, arm):
    import torch
    from torch.nn.functional import cross_entropy
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_pretrained_adapters import AdapterStack, SUPPORTS, mixed_precision
    from train_kam_adapter_preservation import losses

    assert torch.cuda.get_device_name() == DEVICE
    f = work / "llama-gradient-interference-manifest.json"
    spec = read(f)
    assert spec["protocol"] == PROTOCOL and spec["source_sha256"] == digest(Path(__file__))
    assert spec["trajectory_sha256"] == digest(parent / "llama-trajectory-manifest.json")
    label = f"{seed}-{arm}"
    lock = spec["checkpoint_pins"][label]
    assert lock["receipt_sha256"] == digest(parent / f"llama-trajectory-{label}.json")
    data = {}
    for split, panel in spec["windows"].items():
        data[split] = {}
        for domain, details in panel.items():
            path = root / f"{domain}-{split}.u32"
            assert digest(path) == details["source_sha256"]
            values = np.fromfile(path, dtype="<u4")
            matrix = np.stack([values[i:i + CONTEXT + 1] for i in details["offsets"]]).astype(np.int64)
            data[split][domain] = torch.as_tensor(matrix, device="cuda")

    model, _ = load_registered_model(root)
    stack = AdapterStack(model, arm, seed=seed, layers=layers_for(model))
    named = tuple(stack.modules.named_parameters())
    params = tuple(p for _, p in named)
    groups = tuple([i for i, (k, _) in enumerate(named) if k.startswith(f"{layer}.")] for layer in range(len(stack.modules)))
    support_params = [i for i, (k, _) in enumerate(named) if k.endswith("experts.values")]
    zero = tuple(torch.zeros_like(p) for p in params)

    def per_window(packed):
        with mixed_precision():
            hidden = model.model(input_ids=packed[:, :-1], use_cache=False).last_hidden_state[:, -TARGET:]
            logits = model.lm_head(hidden).float()
            values = cross_entropy(logits.flatten(0, 1), packed[:, -TARGET:].reshape(-1), reduction="none")
            return values.reshape(len(packed), TARGET).mean(-1)

    def query(with_gradient):
        summary = {}
        grads = {}
        for domain, batches in data["test"].items():
            agg = tuple(torch.zeros_like(p) for p in params)
            cases = []
            for packed in batches.split(4):
                with torch.set_grad_enabled(with_gradient):
                    raw = per_window(packed)
                    if with_gradient:
                        update = torch.autograd.grad(raw.sum() / TEST_N, params)
                        for store, value in zip(agg, update, strict=True):
                            store.add_(value.detach())
                cases.extend(raw.detach().tolist())
            assert len(cases) == TEST_N
            summary[domain] = cases
            if with_gradient:
                grads[domain] = agg
        return summary, grads

    def fit(phase):
        gradients, masses = {}, {}
        for domain, batches in data["validation"].items():
            agg = tuple(torch.zeros_like(p) for p in params)
            routes = [torch.zeros(SUPPORTS, device="cuda") for _ in stack.modules]
            hooks = []
            if arm == "kam":
                for i, layer in enumerate(stack.modules):
                    def capture(_module, inputs, _output, index=i):
                        route = inputs[1]
                        if stack.active:
                            routes[index].scatter_add_(0, route.indices.detach().flatten(),
                                                      route.weights.detach().float().flatten())
                    hooks.append(layer.experts.register_forward_hook(capture))
            try:
                for packed in batches.split(4):
                    ce, kl = losses(model, stack, packed, .5, phase)
                    update = torch.autograd.grad((ce + .5 * kl) * (len(packed) / FIT_N), params)
                    for store, val in zip(agg, update, strict=True):
                        store.add_(val.detach())
            finally:
                for hook in hooks:
                    hook.remove()
            gradients[domain], masses[domain] = agg, routes
        return gradients, masses

    result = {}
    for age in AGES:
        p = parent / f"{label}/snapshots/{age}.pt"
        assert digest(p) == lock["snapshots"][str(age)]
        snapshot = torch.load(p, map_location="cpu", weights_only=True)
        assert snapshot["step"] == age
        stack.modules.load_state_dict(snapshot["adapter"])
        gradients, mass = fit(age % 4)
        original, queries = query(True)
        zero_move, zero_clip, ref_rate = optimizer_step(stack, snapshot, zero)
        assert zero_clip == 0.
        no_gradient, _ = query(False)
        interventions = {}
        for source in DATASETS:
            movement, clip, rate = optimizer_step(stack, snapshot, gradients[source])
            assert rate == ref_rate
            measured, _ = query(False)
            incremental = tuple(a - b for a, b in zip(movement, zero_move, strict=True))
            interventions[source] = {"post": measured, "grad_norm_before_clip": clip,
                                     "first_order_absolute": {t: scalar_product(queries[t], movement) for t in DATASETS},
                                     "first_order_incremental": {t: scalar_product(queries[t], incremental) for t in DATASETS}}
        similarities = {}
        for a, b in combinations(DATASETS, 2):
            g, h = gradients[a], gradients[b]
            similarities[f"{a}-{b}"] = {
                "all": cosine(g, h), "layers": [cosine([g[i] for i in group], [h[i] for i in group]) for group in groups],
                "route_mass_overlap": [overlap(s, t) for s, t in zip(mass[a], mass[b], strict=True)] if arm == "kam" else None,
                "support_gradient_overlap": [overlap(g[i].norm(dim=-1), h[i].norm(dim=-1)) for i in support_params],
                "support_gradient_cosine": [cosine((g[i],), (h[i],)) for i in support_params]}
        stack.modules.load_state_dict(snapshot["adapter"])
        replay, _ = query(False)
        assert max(abs(float(u) - float(v)) for k in DATASETS
                   for u, v in zip(original[k], replay[k], strict=True)) <= 1e-5
        result[str(age)] = {"native": original, "reference_zero_data_gradient": no_gradient, "lr": ref_rate,
                            "interventions": interventions, "fit_gradients": similarities}
        print(seed, arm, age, flush=True)
    stack.close()
    write_json(work / f"llama-gradient-interference-{label}.json", {
        "protocol": PROTOCOL, "manifest_sha256": digest(f), "source_sha256": spec["source_sha256"],
        "seed": seed, "arm": arm, "gpu": DEVICE, "torch": str(torch.__version__), "results": result,
    })


def summary(work, out):
    f = work / "llama-gradient-interference-manifest.json"
    spec = read(f)
    assert spec["protocol"] == PROTOCOL and spec["source_sha256"] == digest(Path(__file__))
    pins = {f.stem: digest(f)}
    data = {}
    for seed, arm in product(SEEDS, ARMS):
        path = work / f"llama-gradient-interference-{seed}-{arm}.json"
        r = read(path)
        assert (r["seed"], r["arm"]) == (seed, arm) and r["protocol"] == PROTOCOL
        assert r["manifest_sha256"] == digest(f) and r["source_sha256"] == spec["source_sha256"]
        pins[path.stem] = digest(path)
        data[seed, arm] = r["results"]
    rng = np.random.default_rng(574403)
    draws = {d: rng.integers(TEST_N, size=(10000, TEST_N)) for d in DATASETS}

    def changes(records, source, target, reference):
        array = np.asarray([np.array(r["interventions"][source]["post"][target]) - r[reference][target] for r in records])
        assert array.shape == (len(SEEDS), TEST_N) and np.isfinite(array).all()
        return array

    def estimate(values, target):
        return {"mean": float(values.mean()), "seeds": values.mean(axis=1).tolist(),
                "paired95": np.quantile(values.mean(axis=0)[draws[target]].mean(axis=1), (.025, .975)).tolist()}

    rows = {}
    for age in map(str, AGES):
        matrices, harms = {}, {}
        for arm in ARMS:
            records = [data[seed, arm][age] for seed in SEEDS]
            matrix = {}
            terms = []
            for source, target in product(DATASETS, repeat=2):
                residual = changes(records, source, target, "reference_zero_data_gradient")
                absolute = changes(records, source, target, "native")
                observed = estimate(residual, target)
                predicted = [r["interventions"][source]["first_order_incremental"][target] for r in records]
                matrix[f"{source}-{target}"] = {
                    "observed_absolute": estimate(absolute, target), "observed_incremental": observed,
                    "predicted_incremental_by_seed": predicted,
                    "sign_agreement": int(sum(a * b > 0 for a, b in zip(observed["seeds"], predicted, strict=True)))}
                if (source, target) in PAIRS:
                    terms.append((target, residual))
            arrays = np.stack([delta for _, delta in terms])
            samples = np.stack([delta.mean(axis=0)[draws[t]].mean(axis=1) for t, delta in terms])
            harms[arm] = {"central": float(np.maximum(arrays.mean(axis=(1, 2)), 0.).mean()),
                          "bootstrap": np.maximum(samples, 0.).mean(axis=0),
                          "per_seed": np.maximum(arrays.mean(axis=2), 0.).mean(axis=0)}
            matrices[arm] = {"matrix": matrix, "fit_gradients": [r["fit_gradients"] for r in records],
                             "lr_by_seed": [r["lr"] for r in records]}
        benefit = harms["dot"]["central"] - harms["kam"]["central"]
        span = np.quantile(harms["dot"]["bootstrap"] - harms["kam"]["bootstrap"], (.025, .975)).tolist()
        seeds = (harms["dot"]["per_seed"] - harms["kam"]["per_seed"]).tolist()
        rows[age] = {"arms": matrices, "average_positive_off_diagonal_nll":
                     {arm: h["central"] for arm, h in harms.items()},
                     "dot_minus_kam_harm": {"mean": benefit, "paired95": span, "seeds": seeds},
                     "gate": benefit >= MIN_GAIN and span[0] > 0 and sum(x > 0 for x in seeds) >= 2}
    write_json(out, {"protocol": PROTOCOL, "raw_sha256": pins, "primary_gate": rows["256"]["gate"], "ages": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "summary"))
    parser.add_argument("work", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--layers", type=Path)
    parser.add_argument("--index", type=int, choices=range(len(SEEDS) * len(ARMS)))
    a = parser.parse_args()
    if a.phase == "freeze":
        freeze(a.work, a.parent, a.layers, a.target)
    elif a.phase == "run":
        seed, arm = list(product(SEEDS, ARMS))[a.index]
        run(a.work, a.parent, a.target, seed, arm)
    else:
        summary(a.work, a.target)
