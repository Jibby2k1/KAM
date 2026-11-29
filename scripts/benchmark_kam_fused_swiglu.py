#!/usr/bin/env python3
"""Test BF16-rounding-preserving fusion of the Llama SiLU and multiply."""
import argparse
from contextlib import contextmanager
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from benchmark_kam_causal_proxy_tiles import SHAPES
from benchmark_kam_sparse_kernel_tuning import TunedAttention, read
from benchmark_kam_sparse_live_read import profile
from eval_kam_backbone_shortlist import load
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json

PROTOCOL = "kam-bf16-swiglu-fusion-v1"
POLICIES = ("flash", "tuned")
MODES = ("separate", "fused")


@triton.jit
def fused_kernel(gate, up, out, count, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    mask = i < count
    value = tl.load(gate + i, mask, other=0).to(tl.float32)
    expanded = tl.load(up + i, mask, other=0).to(tl.float32)
    # Match the separate SiLU's rounding before the BF16 product is formed.
    activated = tl.div_rn(value, 1.0 + libdevice.exp(-value)).to(tl.bfloat16).to(tl.float32)
    tl.store(out + i, activated * expanded, mask)


def fused_swiglu(gate, up):
    assert gate.shape == up.shape and gate.is_contiguous() and up.is_contiguous()
    assert gate.dtype == up.dtype == torch.bfloat16 and gate.is_cuda and up.is_cuda
    output = torch.empty_like(gate)
    elems = gate.numel()
    assert 0 < elems < 2**31
    fused_kernel[(triton.cdiv(elems, 1024),)](gate, up, output, elems, 1024)
    return output


def bit_audit(ordinary, fused):
    assert ordinary.is_contiguous() and fused.is_contiguous()
    return {"elements": ordinary.numel(), "equal": int((ordinary.view(torch.int16) == fused.view(torch.int16)).sum()),
            "max_abs_error": float((ordinary.float() - fused.float()).abs().max())}


def exhaustive_gate_audit():
    encoded = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gate = encoded[encoded.isfinite()]
    one = torch.ones_like(gate)
    reference = torch.nn.functional.silu(gate) * one
    candidate = fused_swiglu(gate, one)
    return bit_audit(reference, candidate)


class LlamaSwiGLU:
    def __init__(self, model):
        assert model.config.hidden_act == "silu"
        self.active = False
        self.audit = False
        self.records = []
        self.modules = [(layer.mlp, layer.mlp.forward) for layer in model.model.layers]
        assert all(mlp.gate_proj.bias is None and mlp.up_proj.bias is None for mlp, _ in self.modules)

    @contextmanager
    def installed(self):
        for idx, (mlp, original) in enumerate(self.modules):
            def forward(hidden, mlp=mlp, original=original, idx=idx):
                if not self.active:
                    return original(hidden)
                gate, up = mlp.gate_proj(hidden), mlp.up_proj(hidden)
                activated = fused_swiglu(gate, up)
                if self.audit and idx in (0, len(self.modules)//2, len(self.modules)-1):
                    self.records.append({"layer": idx} | bit_audit(mlp.act_fn(gate) * up, activated))
                return mlp.down_proj(activated)
            mlp.forward = forward
        try:
            yield
        finally:
            for mlp, original in self.modules:
                mlp.forward = original


@torch.inference_mode()
def run(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU
    batch, width = SHAPES[index]
    shape = f"{batch}x{width}"
    schedule = work / "sparse-kernel-calibration.json"
    fixture, inputs = work / "transfer-manifest.json", work / f"transfer-{width}.json"
    assert digest(inputs) == read(fixture)["fixture"][str(width)]["sha256"]
    model, stack, projection, _, checkpoint, attention = load(root, source, work, SEEDS[0], TunedAttention)
    attention.config = read(schedule)["selected"][shape]
    data = read(inputs)
    activation = LlamaSwiGLU(model)
    gate = exhaustive_gate_audit()

    def run_logits(policy, mode, tokens):
        attention.mode = policy
        activation.active = mode == "fused"
        mask = torch.ones_like(tokens, dtype=torch.bool)
        return next_logits(model, stack, tokens, mask, projection=projection)[0]

    outcomes = {}
    with attention.installed(), activation.installed():
        for policy in POLICIES:
            rows = []
            activation.records.clear()
            activation.audit = True
            for start in range(0, 8, batch):
                tokens = torch.tensor([row["ids"] for row in data["retrieval"][start:start+batch]], device="cuda")
                original, fused = (run_logits(policy, name, tokens) for name in MODES)
                rows.append({"elements": original.numel(), "equal": int((original == fused).sum()),
                             "max_abs_error": float((original-fused).abs().max())})
            activation.audit = False
            verify = [gate, *activation.records, *rows]
            correct = all(row["elements"] == row["equal"] for row in verify)
            timing = None
            if correct:
                tokens = torch.tensor([book["windows"][0][:-1] for book in data["pg19"][:batch]], device="cuda")
                timing = profile({name: lambda name=name: run_logits(policy, name, tokens) for name in MODES}, repeats=15)
            outcomes[policy] = {"pass": correct, "logits": rows, "activations": activation.records.copy(), "timing": timing}
    write_json(work / f"fused-swiglu-{shape}.json", {"protocol": PROTOCOL, "shape": shape, "gpu": GPU,
        "checkpoint_sha256": checkpoint, "fixture_sha256": digest(fixture), "config_sha256": digest(schedule),
        "gate_audit": gate, "outcomes": outcomes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("index", type=int, choices=range(len(SHAPES)))
    a = parser.parse_args()
    run(a.root, a.source, a.work, a.index)
