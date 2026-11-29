#!/usr/bin/env python3
"""Resolve CUDA activity outside the original attention and MLP profiling scopes."""
import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function

from benchmark_kam_causal_proxy_tiles import SHAPES
from benchmark_kam_sparse_kernel_tuning import TunedAttention, read
from eval_kam_backbone_shortlist import load
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from profile_kam_prefill_components import ranges

PROTOCOL = "kam-prefill-unassigned-v1"
MODES = ("flash", "tuned")


@contextmanager
def extra_ranges(model):
    names = ("input_layernorm", "post_attention_layernorm")
    scopes = [(getattr(layer, n), n) for layer in model.model.layers for n in names]
    scopes.extend(((model.model.norm, "final_norm"), (model.model.embed_tokens, "embedding"),
                   (model.model.rotary_emb, "rotary"), (model.lm_head, "lm_head")))
    originals = []
    for module, name in scopes:
        function = module.forward
        originals.append((module, function))

        def forward(*args, _name=name, _function=function, **kwargs):
            with record_function("kam:" + _name):
                return _function(*args, **kwargs)

        module.forward = forward
    try:
        yield
    finally:
        for module, function in originals:
            module.forward = function


def collect(action):
    torch.cuda.synchronize()
    with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as trace:
        action()
        torch.cuda.synchronize()
    total, attributed, cpu_ops, unlinked_kernels = Counter(), Counter(), Counter(), Counter()
    cuda_count, correlated_count = 0, 0
    for event in trace.events():
        if event.device_type == DeviceType.CUDA:
            total[event.name] += event.device_time_total
            cuda_count += 1
        elif event.device_type == DeviceType.CPU and not event.is_async and event.kernels:
            parent = event
            while parent is not None and not parent.name.startswith("kam:"):
                parent = parent.cpu_parent
            label = "outside_labelled_scopes" if parent is None else parent.name.removeprefix("kam:")
            for kernel in event.kernels:
                duration = kernel.duration
                attributed[label] += duration
                unlinked_kernels[kernel.name] += duration
                correlated_count += 1
                if parent is None:
                    cpu_ops[event.name] += duration
    device_time, linked_time = sum(total.values()), sum(attributed.values())
    assert cuda_count > 0 and correlated_count > 0 and device_time > 0 and linked_time > 0
    difference = total - unlinked_kernels
    return {"cuda_us": device_time, "attached_us": linked_time, "cuda_events": cuda_count,
            "attached_events": correlated_count, "attached_scope_us": dict(attributed),
            "unlabelled_cpu_ops_us": dict(cpu_ops.most_common(24)),
            "top_device_kernels_us": dict(total.most_common(16)),
            "top_unmatched_device_names_us": dict(difference.most_common(16))}


@torch.inference_mode()
def run(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU
    batch, width = SHAPES[index]
    shape = f"{batch}x{width}"
    setting = work / "sparse-kernel-calibration.json"
    fixture, tokens_p = work / "transfer-manifest.json", work / f"transfer-{width}.json"
    assert digest(tokens_p) == read(fixture)["fixture"][str(width)]["sha256"]
    model, stack, projection, _, checkpoint, attention = load(root, source, work, SEEDS[0], TunedAttention)
    attention.config = read(setting)["selected"][shape]
    values = read(tokens_p)["pg19"][:batch]
    tokens = torch.tensor([x["windows"][0][:-1] for x in values], device="cuda")
    mask = torch.ones_like(tokens, dtype=torch.bool)

    def action(mode):
        attention.mode = mode
        return next_logits(model, stack, tokens, mask, projection=projection)[0]

    results = {mode: [] for mode in MODES}
    with attention.installed():
        baseline = {mode: action(mode) for mode in MODES}
        with ranges(model, stack, attention), extra_ranges(model):
            for mode in MODES:
                assert torch.equal(baseline[mode], action(mode))
            for order in (MODES, MODES[::-1], MODES):
                for mode in order:
                    results[mode].append(collect(lambda: action(mode)))
    write_json(work / f"prefill-breakdown-{shape}.json", {"protocol": PROTOCOL, "gpu": GPU, "seed": SEEDS[0],
        "shape": shape, "checkpoint_sha256": checkpoint, "fixture_sha256": digest(fixture), "config_sha256": digest(setting),
        "traces": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("index", type=int, choices=range(len(SHAPES)))
    a = parser.parse_args()
    run(a.root, a.source, a.work, a.index)
