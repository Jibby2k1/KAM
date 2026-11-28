"""Reference and fused-SDPA protected block attention on Apple MLX."""
import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

BLOCK = 64
GROUP = 16
TILE = 32
SLOTS = 8
NATIVE_PREFIX = BLOCK * SLOTS
TILES_PER_BATCH = 16


def ceil_to(value, step):
    return (value + step - 1) // step * step


def protected_prefill(query, key, value, scale, *, tail=0):
    """Keep the first, current and previous blocks plus five routed blocks."""
    batch, heads, width, dim = query.shape
    assert batch == 1 and key.shape == value.shape and key.shape[2] == width
    stop = max(0, (width - tail) // TILE * TILE) if tail else width
    if stop <= NATIVE_PREFIX:
        return mx.fast.scaled_dot_product_attention(query, key, value, scale=scale, mask="causal")

    exact_prefix = mx.fast.scaled_dot_product_attention(
        query[:, :, :NATIVE_PREFIX], key[:, :, :NATIVE_PREFIX], value[:, :, :NATIVE_PREFIX],
        scale=scale, mask="causal")
    kv_heads = key.shape[1]
    kpad = ceil_to(width, BLOCK) - width
    qpad = ceil_to(stop, TILE) - stop
    k = mx.pad(key[0], [(0, 0), (0, kpad), (0, 0)])
    v = mx.pad(value[0], [(0, 0), (0, kpad), (0, 0)])
    q = mx.pad(query[0, :, NATIVE_PREFIX:stop], [(0, 0), (0, qpad), (0, 0)])
    tiles = q.reshape(heads, -1, TILE, dim)
    starts = mx.arange(NATIVE_PREFIX, stop, TILE)
    current = starts // BLOCK
    block_ids = mx.arange(k.shape[1] // BLOCK)
    kv_of_head = mx.arange(heads) // (heads // kv_heads)
    mean = k.reshape(kv_heads, -1, GROUP, dim).astype(mx.float32).mean(2).astype(k.dtype)
    coarse = (tiles[:, :, 0] @ mean[kv_of_head].swapaxes(-1, -2))
    coarse = coarse.reshape(heads, -1, k.shape[1] // BLOCK, BLOCK // GROUP).max(-1)
    eligible = (block_ids < current[:, None] - 1) & (block_ids > 0)
    ranked = mx.argsort(mx.where(eligible, -coarse, mx.inf), axis=-1)[..., :SLOTS - 3]
    fixed = mx.stack((mx.zeros_like(current), current - 1, current), axis=-1)
    fixed = mx.broadcast_to(fixed, (heads, starts.size, 3))
    blocks = mx.sort(mx.concatenate((fixed, ranked), axis=-1), axis=-1)
    offsets = mx.arange(BLOCK)
    indices = (blocks[..., None] * BLOCK + offsets).reshape(heads, starts.size, SLOTS * BLOCK)
    row_offsets = mx.arange(TILE)
    decoded = [exact_prefix]
    for first in range(0, starts.size, TILES_PER_BATCH):
        index = slice(first, first + TILES_PER_BATCH)
        routed = indices[:, index]
        gathered_keys = k[kv_of_head[:, None, None], routed]
        gathered_values = v[kv_of_head[:, None, None], routed]
        positions = starts[index, None] + row_offsets
        causal = (routed[:, :, None, :] <= positions[:, :, None]) & (routed[:, :, None, :] < width)
        computed = mx.fast.scaled_dot_product_attention(
            tiles[:, index], gathered_keys, gathered_values, scale=scale, mask=causal)
        decoded.append(computed.reshape(1, heads, -1, dim))
    sparse_prefix = mx.concatenate(decoded, axis=2)[:, :, :stop]
    if tail:
        positions = mx.arange(stop, width)
        mask = mx.arange(width) <= positions[:, None]
        end = mx.fast.scaled_dot_product_attention(query[:, :, stop:], key, value, scale=scale, mask=mask)
        return mx.concatenate((sparse_prefix, end), axis=2)
    return sparse_prefix


class BlockShortlist(nn.Module):
    """Preserve a loaded Llama attention module's projections and RoPE."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.tail = 0

    def __call__(self, x, mask=None, cache=None):
        assert cache is None and mask in (None, "causal")
        source = self.original
        batch, width, _ = x.shape
        query = source.q_proj(x).reshape(batch, width, source.n_heads, -1).transpose(0, 2, 1, 3)
        key = source.k_proj(x).reshape(batch, width, source.n_kv_heads, -1).transpose(0, 2, 1, 3)
        value = source.v_proj(x).reshape(batch, width, source.n_kv_heads, -1).transpose(0, 2, 1, 3)
        query = source.rope(query)
        key = source.rope(key)
        output = protected_prefill(query, key, value, source.scale, tail=self.tail)
        return source.o_proj(output.transpose(0, 2, 1, 3).reshape(batch, width, -1))


def fixture_gate():
    """Check causal padding, grouped heads and tail against a NumPy reference."""
    rng = np.random.default_rng(385034)
    report = {}
    for heads, kv_heads, width, tail in ((2, 2, 611, 0), (4, 2, 711, 0), (4, 2, 1237, 256)):
        dim = 64
        scale = 1 / math.sqrt(dim)
        query = rng.normal(size=(heads, width, dim)).astype(np.float32)
        keys = rng.normal(size=(kv_heads, width, dim)).astype(np.float32)
        values = rng.normal(size=keys.shape).astype(np.float32)
        padded = np.pad(keys, ((0, 0), (0, ceil_to(width, BLOCK) - width), (0, 0)))
        means = padded.reshape(kv_heads, -1, GROUP, dim).mean(axis=2)
        hand = np.empty(query.shape, dtype=np.float32)
        threshold = (width - tail) // TILE * TILE if tail else width
        for head in range(heads):
            kv = head // (heads // kv_heads)
            for t in range(width):
                if t < NATIVE_PREFIX or t >= threshold:
                    read = np.arange(t + 1)
                else:
                    current = t // BLOCK
                    representative = query[head, t // TILE * TILE]
                    ranks = (means[kv] @ representative).reshape(-1, BLOCK // GROUP).max(axis=1)
                    ranks[0] = -np.inf
                    ranks[current - 1:] = -np.inf
                    selected = np.argsort(-ranks, kind="stable")[:SLOTS-3]
                    all_blocks = np.r_[0, selected, current - 1, current]
                    read = (all_blocks[:, None] * BLOCK + np.arange(BLOCK)).reshape(-1)
                    read = read[read <= t]
                score = (keys[kv, read] @ query[head, t]) * scale
                weights = np.exp(score - score.max())
                hand[head, t] = (weights / weights.sum()) @ values[kv, read]
        with mx.stream(mx.cpu):
            tensors = [mx.array(x)[None] for x in (query, keys, values)]
            cpu = np.asarray(protected_prefill(*tensors, scale, tail=tail))[0]
            dense_cpu = np.asarray(mx.fast.scaled_dot_product_attention(
                *tensors, scale=scale, mask="causal"))[0]
        with mx.stream(mx.gpu):
            gpu = np.asarray(protected_prefill(*tensors, scale, tail=tail))[0]
            dense_gpu = np.asarray(mx.fast.scaled_dot_product_attention(
                *tensors, scale=scale, mask="causal"))[0]
        key = f"{heads}-{kv_heads}-{width}-{tail}"
        cpu_error = float(np.max(np.abs(hand - cpu)))
        sparse_error = float(np.max(np.abs(hand - gpu)))
        dense_error = float(np.max(np.abs(dense_cpu - dense_gpu)))
        assert np.allclose(hand, cpu, atol=8e-5, rtol=8e-5), (key, cpu_error)
        # The GPU SDPA arithmetic also rounds the unmodified dense baseline.
        assert sparse_error <= max(.001, 2 * dense_error) and sparse_error < .006, (key, sparse_error, dense_error)
        report[key] = {"cpu_reference_max_abs": cpu_error, "gpu_sparse_max_abs": sparse_error,
                       "gpu_dense_max_abs": dense_error}
    return report
