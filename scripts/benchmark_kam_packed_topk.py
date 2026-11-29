#!/usr/bin/env python3
"""Benchmark an exact packed priority top-k against greedy shortlist selection."""
import argparse
from pathlib import Path

import torch

from benchmark_kam_causal_proxy_tiles import SHAPES, samples
from benchmark_kam_sparse_kernel_tuning import CONFIGS, TunedAttention
from benchmark_kam_sparse_live_read import profile
from eval_kam_backbone_shortlist import load
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_backbone_block_attention import block_attention, block_routes
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read


PROTOCOL = "kam-protected-packed-topk-v1"
MODES = {"greedy": False, "packed": True}


def launch(config, q, k, v, scaling=None, *, packed=False, record_routes=False):
    dispatch, prefill = CONFIGS[config]
    return block_attention(q, k, v, scaling, keep_first=True, dispatch_proxy=dispatch,
                           prefill_launch=prefill, record_routes=record_routes, packed_topk=packed)


class PackedAttention(TunedAttention):
    def forward(self, module, q, k, v, mask, dropout=0.0, scaling=None, **kwargs):
        if self.mode not in MODES:
            return super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)
        assert mask is None and not dropout and module.is_causal and q.size(-2) == k.size(-2)
        return launch(self.config, q, k, v, scaling, packed=MODES[self.mode]), None


def parity(config, q, k, v):
    ref, route = launch(config, q, k, v, record_routes=True)
    actual, chosen = launch(config, q, k, v, packed=True, record_routes=True)
    same = int((route == chosen).sum())
    same_out = int((ref.view(torch.int16) == actual.view(torch.int16)).sum())
    assert same == route.numel() and same_out == ref.numel()
    return {"route_values": same, "prefill_values": same_out}


@torch.inference_mode()
def run(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU
    torch.manual_seed(351977 + index)
    torch.cuda.manual_seed(351977 + index)
    batch, width = SHAPES[index]
    shape = f"{batch}x{width}"
    schedule = work / "sparse-kernel-calibration.json"
    manifest, input_path = work / "transfer-manifest.json", work / f"transfer-{width}.json"
    assert read(manifest)["fixture"][str(width)]["sha256"] == digest(input_path)
    config = read(schedule)["selected"][shape]
    dispatch, _ = CONFIGS[config]

    q, k, v = samples(batch, width)
    audit = {"random": parity(config, q, k, v), "all_tied": parity(config, torch.zeros_like(q), k, v)}
    odd = samples(1, 617 if width == 4096 else 4093)
    audit["odd_width"] = parity(config, *odd)
    audit["few_blocks"] = parity(config, *samples(1, 103))

    def route(packed):
        return block_routes(q, k, keep_first=True, dispatch_proxy=dispatch, packed_topk=packed)

    def isolated(packed):
        return launch(config, q, k, v, packed=packed)

    model, stack, projection, _, checkpoint, attention = load(root, source, work, SEEDS[0], PackedAttention)
    attention.config = config
    panel = read(input_path)
    deltas, model_values = [], 0
    with attention.installed():
        def forward(mode, tokens):
            attention.mode = mode
            return next_logits(model, stack, tokens, torch.ones_like(tokens, dtype=torch.bool), projection=projection)[0]

        for i in range(0, 8, batch):
            tokens = torch.tensor([p["ids"] for p in panel["retrieval"][i:i + batch]], device="cuda")
            a, b = (forward(mode, tokens) for mode in MODES)
            assert torch.equal(a, b)
            deltas.append(float((a - b).abs().max()))
            model_values += a.numel()
        text = torch.tensor([p["windows"][0][:-1] for p in panel["pg19"][:batch]], device="cuda")
        timing = {
            "full_prefill": profile({mode: lambda mode=mode: forward(mode, text) for mode in MODES}, repeats=15),
            "whole_attention": profile({mode: lambda flag=flag: isolated(flag) for mode, flag in MODES.items()}, repeats=25),
            "means_and_routes": profile({mode: lambda flag=flag: route(flag) for mode, flag in MODES.items()}, repeats=25),
        }
    write_json(work / f"packed-topk-{shape}.json", {"protocol": PROTOCOL, "gpu": GPU, "shape": shape,
        "config": config, "config_sha256": digest(schedule), "fixture_sha256": digest(manifest),
        "checkpoint_sha256": checkpoint, "audit": audit, "exact_model_values": model_values,
        "max_model_abs_difference": max(deltas), "timing": timing})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int, choices=range(len(SHAPES)))
    args = parser.parse_args()
    run(args.root, args.source, args.work, args.index)
