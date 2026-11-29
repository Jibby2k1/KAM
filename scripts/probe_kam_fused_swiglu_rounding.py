#!/usr/bin/env python3
"""Locate the stage and exponent classes of the BF16 SwiGLU parity failures."""
import argparse
from collections import Counter
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from benchmark_kam_fused_swiglu import fused_swiglu
from kam_adapter_preservation import digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json

PROTOCOL = "kam-bf16-swiglu-rounding-probe-v1"
SCALES = (2.0**-120, .25, .5, 1., 1.5, 2., 4., 2.0**100, -1.)


@triton.jit
def isolate(source, activation, count, size: tl.constexpr):
    i = tl.program_id(0) * size + tl.arange(0, size)
    value = tl.load(source+i, i<count, other=0).to(tl.float32)
    result = tl.div_rn(value, 1.0 + libdevice.exp(-value)).to(tl.bfloat16)
    tl.store(activation+i, result, i<count)


def bits(array):
    return array.view(torch.int16).int() & 0xFFFF


def certify(gates, reference, candidate):
    reference, candidate = bits(reference), bits(candidate)
    different = reference != candidate
    a, b, g = (a[different].tolist() for a in (reference, candidate, bits(gates)))
    return {"cases": gates.numel(), "different": len(g),
            "input_exponents": dict(Counter((v >> 7) & 0xFF for v in g)),
            "reference_exponents": dict(Counter((v >> 7) & 0xFF for v in a)),
            "candidate_exponents": dict(Counter((v >> 7) & 0xFF for v in b)),
            "changed_sign_bit": sum((x >> 15) != (y >> 15) for x,y in zip(a,b,strict=True)),
            "examples": [[hex(x),hex(y),hex(z)] for x,y,z in zip(g[:8],a[:8],b[:8],strict=True)]}


@torch.inference_mode()
def run(output):
    assert torch.cuda.get_device_name() == GPU
    patterns = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    inputs = patterns[patterns.isfinite()]
    raw_activation = torch.nn.functional.silu(inputs)
    isolated_activation = torch.empty_like(inputs)
    isolate[(triton.cdiv(inputs.numel(),1024),)](inputs, isolated_activation, inputs.numel(), 1024)
    results = {}
    for coeff in SCALES:
        up = torch.full_like(inputs,coeff)
        result = fused_swiglu(inputs,up)
        actual = raw_activation * up
        staged = isolated_activation * up
        results[str(coeff)] = {"fused_vs_reference":certify(inputs,actual,result),
                               "fused_vs_separate_isolated_activation":certify(inputs,staged,result)}
    kernel_path = Path(__file__).with_name("benchmark_kam_fused_swiglu.py")
    write_json(output, {"protocol":PROTOCOL,"gpu":GPU,"reference_kernel_sha256":digest(kernel_path),
        "activation_only":certify(inputs,raw_activation,isolated_activation), "product_scales":results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
