#!/usr/bin/env python3
"""Share one protected shortlist across two 32-token online-softmax tiles."""
import argparse
from pathlib import Path

import torch

from benchmark_kam_causal_proxy_tiles import SHAPES, samples
from benchmark_kam_sparse_kernel_tuning import CONFIGS, TunedAttention
from benchmark_kam_sparse_live_read import profile
from eval_kam_evidence_loss_extensions import RUNS, load_checkpoint
from eval_kam_long_sparse import language_score, retrieval_score
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_backbone_block_attention import _read_prefill, block_attention, block_routes
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-protected-shared-route-v1"
MODES = {"tile32": False, "tile64": True}


def launch(config, q, k, v, scaling=None, *, share=False, record_routes=False):
    dispatch, prefill = CONFIGS[config]
    return block_attention(q, k, v, scaling, keep_first=True, dispatch_proxy=dispatch,
                           prefill_launch=prefill, record_routes=record_routes, share_route=share)


class SharedRouteAttention(TunedAttention):
    def forward(self, module, q, k, v, mask, dropout=0.0, scaling=None, **kwargs):
        if self.mode not in MODES:
            return super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)
        assert mask is None and not dropout and module.is_causal and q.size(-2) == k.size(-2)
        return launch(self.config, q, k, v, scaling, share=MODES[self.mode]), None


def bitwise(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def kernel_audit(config, q, k, v):
    _, full = launch(config, q, k, v, record_routes=True)
    received, shared = launch(config, q, k, v, share=True, record_routes=True)
    assert torch.equal(shared, full[..., ::2, :])
    expanded = shared.repeat_interleave(2, dim=-2)[..., :full.size(-2), :].contiguous()
    _, prefill = CONFIGS[config]
    expected = _read_prefill(q, k, v, expanded, None, None, prefill, 1)
    assert bitwise(received, expected)
    prefix = max(1, q.size(-2)*2//3-1)
    reseeded = [torch.cat((x[..., :prefix, :], -x[..., prefix:, :]), dim=-2) for x in (q,k,v)]
    other, _ = launch(config, *reseeded, share=True, record_routes=True)
    shorter, _ = launch(config, *(x[..., :prefix, :] for x in (q,k,v)), share=True, record_routes=True)
    assert bitwise(received[:, :prefix], other[:, :prefix]) and bitwise(received[:, :prefix], shorter)
    return {"matched_shared_slots": shared.numel(), "prefill_values": expected.numel(),
            "audited_prefix_tokens": prefix, "exact_prefix_values_per_edit": shorter.numel()}


def schedule_and_inputs(work, width):
    schedule = work / "sparse-kernel-calibration.json"
    manifest = work / "transfer-manifest.json"
    inputs = work / f"transfer-{width}.json"
    assert read(manifest)["fixture"][str(width)]["sha256"] == digest(inputs)
    return schedule, manifest, inputs


@torch.inference_mode()
def benchmark(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU
    torch.manual_seed(443331 + index)
    batch, width = SHAPES[index]
    shape = f"{batch}x{width}"
    schedule, manifest, inputs = schedule_and_inputs(work, width)
    config = read(schedule)["selected"][shape]
    dispatch, _ = CONFIGS[config]
    q, k, v = samples(batch, width)
    audit = {case: kernel_audit(config, *xs) for case,xs in {
        "random": (q,k,v), "tied": (torch.zeros_like(q),k,v),
        "ragged": samples(1, 617 if width == 4096 else 4093),
        "few_blocks": samples(1, 103)}.items()}

    def route(shared):
        return block_routes(q, k, keep_first=True, dispatch_proxy=dispatch, share_route=shared)

    def whole(shared):
        return launch(config, q, k, v, share=shared)

    warm_index = RUNS.index((SEEDS[0], "evidence"))
    _, provenance, model, stack, projection, _ = load_checkpoint(root, source, work, warm_index)
    attention = SharedRouteAttention(model)
    attention.config = config
    panel = read(inputs)
    tokens = torch.tensor([p["windows"][0][:-1] for p in panel["pg19"][:batch]], device="cuda")
    mask = torch.ones_like(tokens, dtype=torch.bool)

    def forward(mode):
        attention.mode = mode
        return next_logits(model, stack, tokens, mask, projection=projection)[0]

    with attention.installed():
        timing = {
            "full_prefill": profile({mode: lambda mode=mode: forward(mode) for mode in (*MODES,"flash")}, repeats=21),
            "whole_attention": profile({mode: lambda flag=flag: whole(flag) for mode,flag in MODES.items()}, repeats=31),
            "means_and_routes": profile({mode: lambda flag=flag: route(flag) for mode,flag in MODES.items()}, repeats=31),
        }
    write_json(work / f"shared-route-timing-{shape}.json", provenance | {"protocol": PROTOCOL, "shape": shape,
        "config": config, "config_sha256": digest(schedule), "fixture_sha256": digest(manifest), "audit": audit,
        "timing": timing})


@torch.inference_mode()
def evaluate(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU
    seed = SEEDS[index]
    checkpoint = RUNS.index((seed, "evidence"))
    _, provenance, model, stack, projection, _ = load_checkpoint(root, source, work, checkpoint)
    attention = SharedRouteAttention(model)
    native = work / "musique-lexical-challenge-train-v2" / "manifest.json"
    native_spec = read(native)
    fresh = work / "replication-manifest.json"
    fresh_inputs = work / "replication-inputs.json"
    assert read(fresh)["input_sha256"] == digest(fresh_inputs)
    results = {}
    with attention.installed():
        for width in (4096,8192):
            schedule, manifest, inputs = schedule_and_inputs(work, width)
            attention.config = read(schedule)["selected"][f"1x{width}"]
            prose = read(inputs)
            difficult = native.with_name(f"challenge-{width}.json")
            assert native_spec["fixture"][str(width)]["sha256"] == digest(difficult)
            panels = {"musique": read(difficult)["original"]}
            if width == 8192:
                panels["fresh_hotpot"] = read(fresh_inputs)
            per_mode = {}
            for mode in (*MODES,"flash"):
                attention.mode = mode
                per_mode[mode] = {label: retrieval_score(model, stack, projection, {"retrieval": prompts},
                                                         context=width) for label,prompts in panels.items()}
                per_mode[mode]["pg19"] = language_score(model, stack, prose, context=width)
            results[str(width)] = per_mode
    write_json(work / f"shared-route-quality-{seed}.json", provenance | {"protocol": PROTOCOL,
        "manifest_sha256": {p.name: digest(p) for p in (schedule, manifest, native, fresh)}, "outcomes": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","source","work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("mode", choices=("benchmark","evaluate"))
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    func = benchmark if args.mode == "benchmark" else evaluate
    func(args.root, args.source, args.work, args.index)
