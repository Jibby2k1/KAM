"""Four fixed independent FP32 partial sums followed by an ordered BF16 store."""
from hashlib import sha256

import triton
import triton.language as tl

from fixed_projection import BLOCK_K, BLOCK_M, BLOCK_N


PARTITIONS = 4
REDUCE_TILE = 256


@triton.jit(do_not_specialize=["rows"])
def _partial_sums(inputs, weights, partial, rows,
                  cols: tl.constexpr, features: tl.constexpr, part_width: tl.constexpr,
                  tm: tl.constexpr, tn: tl.constexpr, tk: tl.constexpr):
    part = tl.program_id(2)
    m = tl.program_id(0) * tm + tl.arange(0, tm)
    n = tl.program_id(1) * tn + tl.arange(0, tn)
    accumulator = tl.zeros((tm, tn), tl.float32)
    for tile in range(tl.cdiv(part_width, tk)):
        inner = tile * tk + tl.arange(0, tk)
        k = part * part_width + inner
        active = (inner < part_width) & (k < features)
        x = tl.load(inputs + m[:, None] * features + k[None, :],
                    (m[:, None] < rows) & active[None, :], other=0)
        w = tl.load(weights + n[None, :] * features + k[:, None],
                    (n[None, :] < cols) & active[:, None], other=0)
        accumulator = tl.dot(x, w, accumulator)
    dst = (part * rows + m[:, None]) * cols + n[None, :]
    tl.store(partial + dst, accumulator, (m[:, None] < rows) & (n[None, :] < cols))


@triton.jit(do_not_specialize=["rows"])
def _ordered_store(partial, result, rows, cols: tl.constexpr, tile: tl.constexpr):
    dst = tl.program_id(0) * tile + tl.arange(0, tile)
    plane = rows * cols
    valid = dst < plane
    p0 = tl.load(partial + dst, valid, other=0)
    p1 = tl.load(partial + plane + dst, valid, other=0)
    p2 = tl.load(partial + 2 * plane + dst, valid, other=0)
    p3 = tl.load(partial + 3 * plane + dst, valid, other=0)
    total = ((p0 + p1) + p2) + p3
    tl.store(result + dst, total.to(tl.bfloat16), valid)


def allocate(torch, inputs, weights):
    assert inputs.ndim == weights.ndim == 2
    assert inputs.is_contiguous() and weights.is_contiguous()
    assert inputs.dtype == weights.dtype == torch.bfloat16
    assert inputs.is_cuda and weights.device == inputs.device
    rows, features = inputs.shape
    cols, weight_features = weights.shape
    assert rows > 0 and cols > 0 and features > 0 and weight_features == features
    partial = torch.empty((PARTITIONS, rows, cols), dtype=torch.float32, device=inputs.device)
    result = torch.empty((rows, cols), dtype=torch.bfloat16, device=inputs.device)
    return partial, result


def partial_sums(inputs, weights, partial):
    rows, features = inputs.shape
    cols = weights.shape[0]
    grid = (triton.cdiv(rows, BLOCK_M), triton.cdiv(cols, BLOCK_N), PARTITIONS)
    return _partial_sums[grid](inputs, weights, partial, rows, cols, features,
                               triton.cdiv(features, PARTITIONS), BLOCK_M, BLOCK_N,
                               BLOCK_K, num_warps=4, num_stages=3)


def ordered_store(partial, result):
    rows, cols = result.shape
    grid = (triton.cdiv(rows * cols, REDUCE_TILE),)
    return _ordered_store[grid](partial, result, rows, cols, REDUCE_TILE,
                                num_warps=4, enable_fp_fusion=False)


def project(torch, inputs, weights, record_kernel=False):
    partial, result = allocate(torch, inputs, weights)
    dots = partial_sums(inputs, weights, partial)
    store = ordered_store(partial, result)
    if record_kernel:
        ptx = tuple(sha256(kernel.asm["ptx"].encode()).hexdigest() for kernel in (dots, store))
        return result, ptx
    return result
