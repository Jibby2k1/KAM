"""Fixed-order BF16 row projection, shared compiled code across row counts."""
from hashlib import sha256

import triton
import triton.language as tl


BLOCK_M = 16
BLOCK_N = 64
BLOCK_K = 32


@triton.jit(do_not_specialize=["rows"])
def _row_projection(inputs, weights, result, rows, output_features: tl.constexpr,
                    input_features: tl.constexpr, tile_m: tl.constexpr,
                    tile_n: tl.constexpr, tile_k: tl.constexpr):
    m = tl.program_id(0) * tile_m + tl.arange(0, tile_m)
    n = tl.program_id(1) * tile_n + tl.arange(0, tile_n)
    accumulator = tl.zeros((tile_m, tile_n), tl.float32)
    for tile in range(tl.cdiv(input_features, tile_k)):
        k = tile * tile_k + tl.arange(0, tile_k)
        x = tl.load(inputs + m[:, None] * input_features + k[None, :],
                    (m[:, None] < rows) & (k[None, :] < input_features), other=0)
        w = tl.load(weights + n[None, :] * input_features + k[:, None],
                    (n[None, :] < output_features) & (k[:, None] < input_features), other=0)
        accumulator = tl.dot(x, w, accumulator)
    tl.store(result + m[:, None] * output_features + n[None, :], accumulator.to(tl.bfloat16),
             (m[:, None] < rows) & (n[None, :] < output_features))


def project(torch, inputs, weights, record_kernel=False):
    assert inputs.ndim == 2 and weights.ndim == 2
    assert inputs.is_contiguous() and weights.is_contiguous()
    assert inputs.dtype == weights.dtype == torch.bfloat16
    assert inputs.is_cuda and weights.device == inputs.device
    rows, features = inputs.shape
    outputs, weight_features = weights.shape
    assert rows > 0 and outputs > 0 and features == weight_features and features > 0
    result = torch.empty((rows, outputs), dtype=inputs.dtype, device=inputs.device)
    grid = (triton.cdiv(rows, BLOCK_M), triton.cdiv(outputs, BLOCK_N))
    kernel = _row_projection[grid](inputs, weights, result, rows, outputs, features,
                                   BLOCK_M, BLOCK_N, BLOCK_K, num_warps=4, num_stages=3)
    return (result, sha256(kernel.asm["ptx"].encode()).hexdigest()) if record_kernel else result
