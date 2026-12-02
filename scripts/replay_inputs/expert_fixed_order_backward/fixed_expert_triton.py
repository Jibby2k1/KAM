"""Bounded NVIDIA serial-per-feature fold for two 32 by 48 K1 value tables."""
import triton
import triton.language as tl


@triton.jit
def _rn_add(a, b):
    return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", constraints="=f,f,f",
                                     args=[a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _fold(Order, Bounds, Grad, Output, FEATURES: tl.constexpr, TILE: tl.constexpr):
    support = tl.program_id(0)
    feature = tl.program_id(1) * TILE + tl.arange(0, TILE)
    live = feature < FEATURES
    at = tl.load(Bounds + support)
    end = tl.load(Bounds + support + 1)
    total = tl.full((TILE,), 0.0, tl.float32)
    # Stage four separate loads while retaining every original addition in order.
    while at + 4 <= end:
        i0 = tl.load(Order + at)
        i1 = tl.load(Order + at + 1)
        i2 = tl.load(Order + at + 2)
        i3 = tl.load(Order + at + 3)
        a = tl.load(Grad + i0 * FEATURES + feature, live, other=0.)
        b = tl.load(Grad + i1 * FEATURES + feature, live, other=0.)
        c = tl.load(Grad + i2 * FEATURES + feature, live, other=0.)
        d = tl.load(Grad + i3 * FEATURES + feature, live, other=0.)
        total = _rn_add(_rn_add(_rn_add(_rn_add(total, a), b), c), d)
        at += 4
    while at < end:
        row = tl.load(Order + at)
        value = tl.load(Grad + row * FEATURES + feature, live, other=0.)
        total = _rn_add(total, value)
        at += 1
    tl.store(Output + support * FEATURES + feature, total, live)


def run(torch, ids, grad, bank, features, return_ptx=False):
    keys, order = torch.sort(ids.reshape(-1), stable=True)
    boundary = torch.arange(bank + 1, dtype=keys.dtype, device=keys.device)
    bounds = torch.searchsorted(keys, boundary, out_int32=True)
    out = torch.empty((bank, features), dtype=grad.dtype, device=grad.device)
    tiled = _fold[(bank, triton.cdiv(features, 32))](order, bounds, grad.contiguous(), out, features, 32,
                                                    num_warps=1, enable_fp_fusion=False)
    return (out, tiled.asm["ptx"]) if return_ptx else out
