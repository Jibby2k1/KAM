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
CORRECTED_PROTOCOL = "kam-bf16-swiglu-fusion-preserve-tiny-v1"
REUSE_PROTOCOL = "kam-bf16-swiglu-gate-reuse-v1"
POLICIES = ("flash", "tuned")
MODES = ("separate", "fused")
SCALES = (2.0**-120, .25, .5, 1., 1.5, 2., 4., 2.0**100, -1.)


@triton.jit
def fused_kernel(gate, up, out, count, block: tl.constexpr, preserve_tiny: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    mask = i < count
    encoded = tl.load(gate + i, mask, other=0)
    value = encoded.to(tl.float32)
    expanded = tl.load(up + i, mask, other=0).to(tl.float32)
    # Match the separate SiLU's rounding before the BF16 product is formed.
    activated = tl.div_rn(value, 1.0 + libdevice.exp(-value)).to(tl.bfloat16)
    if preserve_tiny:
        source = encoded.to(tl.uint16, bitcast=True)
        magnitude = source & 0x7FFF
        # In the first two exponent classes the float32 SiLU is x/2, with
        # one common quantum through the minimum normal. Round odd halves to even.
        half = (source & 0x8000) | ((magnitude >> 1) + ((magnitude & 3) == 3).to(tl.uint16))
        result_bits = tl.where(magnitude < 256, half, activated.to(tl.uint16, bitcast=True)).to(tl.uint16)
        activated = result_bits.to(tl.bfloat16, bitcast=True)
    tl.store(out + i, activated.to(tl.float32) * expanded, mask)


def fused_swiglu(gate, up, *, preserve_tiny=False, reuse_gate=False):
    assert gate.shape == up.shape and gate.is_contiguous() and up.is_contiguous()
    assert gate.dtype == up.dtype == torch.bfloat16 and gate.is_cuda and up.is_cuda
    if reuse_gate:
        assert torch.is_inference_mode_enabled() and gate.untyped_storage().data_ptr() != up.untyped_storage().data_ptr()
    output = gate if reuse_gate else torch.empty_like(gate)
    elems = gate.numel()
    assert 0 < elems < 2**31
    fused_kernel[(triton.cdiv(elems, 1024),)](gate, up, output, elems, 1024, preserve_tiny)
    return output


def bit_audit(ordinary, fused):
    assert ordinary.is_contiguous() and fused.is_contiguous()
    return {"elements": ordinary.numel(), "equal": int((ordinary.view(torch.int16) == fused.view(torch.int16)).sum()),
            "max_abs_error": float((ordinary.float() - fused.float()).abs().max())}


def exhaustive_gate_audit(preserve_tiny, *, reuse_gate=False):
    encoded = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gate = encoded[encoded.isfinite()]
    activation = torch.nn.functional.silu(gate)
    if not preserve_tiny:
        unit = torch.ones_like(gate)
        return {"1.0": bit_audit(activation*unit, fused_swiglu(gate,unit))}
    audits = {}
    for scale in SCALES:
        up = torch.full_like(gate, scale)
        source = gate.clone() if reuse_gate else gate
        a = activation*up
        b = fused_swiglu(source, up, preserve_tiny=True, reuse_gate=reuse_gate)
        both = a.isfinite() & b.isfinite()
        equal = a.view(torch.int16)==b.view(torch.int16)
        audits[str(scale)] = {"elements": a.numel(), "equal": int(equal.sum()),
                              "max_abs_error": float((a[both].float()-b[both].float()).abs().max()),
                              "nonfinite_disagreements": int((~equal & ~both).sum())}
    return audits


class LlamaSwiGLU:
    def __init__(self, model, preserve_tiny):
        assert model.config.hidden_act == "silu"
        self.preserve_tiny = preserve_tiny
        self.mode = "separate"
        self.audit = False
        self.records = []
        self.modules = [(layer.mlp, layer.mlp.forward) for layer in model.model.layers]
        assert all(mlp.gate_proj.bias is None and mlp.up_proj.bias is None for mlp, _ in self.modules)

    @contextmanager
    def installed(self):
        for idx, (mlp, original) in enumerate(self.modules):
            def forward(hidden, mlp=mlp, original=original, idx=idx):
                if self.mode == "separate":
                    return original(hidden)
                gate, up = mlp.gate_proj(hidden), mlp.up_proj(hidden)
                inspect = self.audit and idx in (0, len(self.modules)//2, len(self.modules)-1)
                reference = mlp.act_fn(gate)*up if inspect else None
                activated = fused_swiglu(gate, up, preserve_tiny=self.preserve_tiny, reuse_gate=self.mode=="reuse")
                if inspect:
                    self.records.append({"layer": idx} | bit_audit(reference, activated))
                return mlp.down_proj(activated)
            mlp.forward = forward
        try:
            yield
        finally:
            for mlp, original in self.modules:
                mlp.forward = original


@torch.inference_mode()
def run(root, source, work, index, *, preserve_tiny=False, reuse_gate=False):
    assert torch.cuda.get_device_name() == GPU
    batch, width = SHAPES[index]
    shape = f"{batch}x{width}"
    schedule = work / "sparse-kernel-calibration.json"
    fixture, inputs = work / "transfer-manifest.json", work / f"transfer-{width}.json"
    assert digest(inputs) == read(fixture)["fixture"][str(width)]["sha256"]
    model, stack, projection, _, checkpoint, attention = load(root, source, work, SEEDS[0], TunedAttention)
    attention.config = read(schedule)["selected"][shape]
    data = read(inputs)
    preserve_tiny = preserve_tiny or reuse_gate
    activation = LlamaSwiGLU(model, preserve_tiny)
    modes = (*MODES, "reuse") if reuse_gate else MODES
    primary = modes[-1]
    gates = exhaustive_gate_audit(preserve_tiny)
    all_gates = {"fused": gates}
    if reuse_gate:
        all_gates["reuse"] = exhaustive_gate_audit(preserve_tiny, reuse_gate=True)

    def run_logits(policy, mode, tokens):
        attention.mode = policy
        activation.mode = mode
        mask = torch.ones_like(tokens, dtype=torch.bool)
        return next_logits(model, stack, tokens, mask, projection=projection)[0]

    outcomes = {}
    with attention.installed(), activation.installed():
        for policy in POLICIES:
            trials = {name: {"activations": [], "logits": []} for name in modes[1:]}
            activation.audit = True
            for start in range(0, 8, batch):
                tokens = torch.tensor([row["ids"] for row in data["retrieval"][start:start+batch]], device="cuda")
                original = run_logits(policy, "separate", tokens)
                for name in modes[1:]:
                    activation.records.clear()
                    candidate = run_logits(policy, name, tokens)
                    trials[name]["activations"].extend(activation.records)
                    trials[name]["logits"].append({"elements": original.numel(), "equal": int((original == candidate).sum()),
                                                   "max_abs_error": float((original-candidate).abs().max())})
            activation.audit = False
            for name, trial in trials.items():
                verify = (*all_gates[name].values(), *trial["activations"], *trial["logits"])
                trial["pass"] = all(r["elements"] == r["equal"] for r in verify)
            correct = all(t["pass"] for t in trials.values())
            timing = None
            if correct:
                tokens = torch.tensor([book["windows"][0][:-1] for book in data["pg19"][:batch]], device="cuda")
                timing = profile({name: lambda name=name: run_logits(policy, name, tokens) for name in modes}, repeats=15)
            outcomes[policy] = trials[primary] | {"pass": correct, "timing": timing}
            if reuse_gate:
                outcomes[policy]["variants"] = trials
    protocol = REUSE_PROTOCOL if reuse_gate else CORRECTED_PROTOCOL if preserve_tiny else PROTOCOL
    suffix = "reuse-" if reuse_gate else "corrected-" if preserve_tiny else ""
    identity = {"protocol": protocol, "shape": shape, "gpu": GPU,
        "checkpoint_sha256": checkpoint, "fixture_sha256": digest(fixture), "config_sha256": digest(schedule),
        "gate_audit": all_gates[primary]["1.0"], "outcomes": outcomes}
    if preserve_tiny:
        identity["scale_audits"] = all_gates[primary]
    if reuse_gate:
        identity["out_of_place_scale_audits"] = all_gates["fused"]
    write_json(work / f"fused-swiglu-{suffix}{shape}.json", identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("index", type=int, choices=range(len(SHAPES)))
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--preserve-tiny", action="store_true")
    choices.add_argument("--reuse-gate", action="store_true")
    a = parser.parse_args()
    run(a.root, a.source, a.work, a.index, preserve_tiny=a.preserve_tiny, reuse_gate=a.reuse_gate)
