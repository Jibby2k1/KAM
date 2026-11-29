"""Block-shortlisted softmax attention for unpadded BF16 Llama prefill."""
import math

import torch
import triton
import triton.language as tl

BLOCK = 64
GROUP = 16
QUERY_TILE = 32
BUDGET = 8
HEAD_DIM = 128


@triton.jit
def _mean_keys(K, Means, N: tl.constexpr, M: tl.constexpr, H: tl.constexpr,
               KB: tl.constexpr, KH: tl.constexpr, KT: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    group, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = group * G + tl.arange(0, G)
    dims = tl.arange(0, D)
    k = tl.load(K + batch * KB + head * KH + rows[:, None] * KT + dims[None, :], rows[:, None] < N, 0)
    mean = tl.sum(k.to(tl.float32), axis=0) / tl.minimum(G, N - group * G)
    tl.store(Means + ((batch * H + head) * M + group) * D + dims, mean)


@triton.jit
def _routes(Q, Means, Route, Span, N: tl.constexpr, M: tl.constexpr, T: tl.constexpr, H: tl.constexpr,
            KV: tl.constexpr, QB: tl.constexpr, QH: tl.constexpr, QT: tl.constexpr, R: tl.constexpr,
            B: tl.constexpr, SR: tl.constexpr, TS: tl.constexpr, SB: tl.constexpr,
            D: tl.constexpr, DOT_DIM: tl.constexpr, SLOTS: tl.constexpr, KEEP_FIRST: tl.constexpr, PINNED: tl.constexpr,
            USE_SPAN: tl.constexpr, SPAN_FROM: tl.constexpr, GROUP_OFFSET: tl.constexpr,
            PACKED_TOPK: tl.constexpr):
    group, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    group += GROUP_OFFSET
    tiles = group * R + tl.arange(0, R)
    rows = tiles * TS
    dim = tl.arange(0, DOT_DIM)
    proxy = tl.arange(0, SB)
    blocks = tl.arange(0, SB // SR)
    kv = head // (H // KV)
    coarse_scores = tl.full((R, SB), 0, tl.float32)
    for start in range(D // DOT_DIM):
        ch = start * DOT_DIM + dim
        q = tl.load(Q + batch * QB + head * QH + rows[:, None] * QT + ch[None, :], rows[:, None] < N, 0)
        means = tl.load(Means + ((batch * KV + kv) * M + proxy[None, :]) * D + ch[:, None], proxy[None, :] < M, 0)
        coarse_scores = tl.dot(q, means, coarse_scores)
    coarse = tl.max(tl.reshape(coarse_scores, (R, SB // SR, SR)), axis=2)
    position = rows // B
    # Score the current and previous blocks directly. All routed proxies precede both.
    coarse = tl.where(blocks[None, :] < position[:, None] - 1, coarse, float("-inf"))
    for i in tl.static_range(len(PINNED)):
        coarse = tl.where(blocks[None, :] == PINNED[i], float("-inf"), coarse)
    if USE_SPAN:
        first = tl.load(Span + 2 * batch)
        stop = tl.load(Span + 2 * batch + 1)
        active = rows >= SPAN_FROM
        contains = (blocks >= first) & (blocks < stop)
        coarse = tl.where(active[:, None] & contains[None, :], float("-inf"), coarse)
    output = Route + ((batch * H + head) * T + tiles) * SLOTS
    tl.store(output, position, tiles < T)
    tl.store(output + 1, position - 1, tiles < T)
    has_first = position < 2
    if PACKED_TOPK and SB // SR >= 8:
        # IEEE float32 ordering for finite scores and the -inf mask. Treat both
        # signed zeros as one score before preferring smaller block IDs on ties.
        bits = tl.where(coarse == 0.0, 0, coarse.to(tl.uint32, bitcast=True)).to(tl.uint32)
        score_order = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
        stride: tl.constexpr = SB // SR
        priority = score_order.to(tl.uint64) * stride + (stride - 1 - blocks[None, :]).to(tl.uint64)
        ordered = tl.topk(priority, k=8)
        for rank in tl.static_range(2, SLOTS):
            index = tl.full((R, 1), rank - 2, tl.int32)
            best = tl.gather(ordered, index, axis=1).reshape((R,))
            loc = (stride - 1 - best % stride).to(tl.int32)
            # Argmax of an entirely masked row returns index zero repeatedly.
            loc = tl.where(best // stride == 0x007fffff, 0, loc)
            if rank == SLOTS - 1:
                loc = tl.where(has_first, loc, 0)
            tl.store(output + rank, loc, tiles < T)
            has_first = has_first | (loc == 0)
    else:
        for rank in tl.static_range(2, SLOTS):
            loc = tl.argmax(coarse, axis=1, tie_break_left=True)
            if rank - 2 < len(PINNED):
                loc = tl.where(PINNED[rank - 2] < position - 1, PINNED[rank - 2], loc)
            if USE_SPAN and rank < SLOTS - 1:
                pin = first + rank - 2
                loc = tl.where(active & (pin < stop) & (pin < position - 1), pin, loc)
            if KEEP_FIRST and rank == SLOTS - 1:
                loc = tl.where(has_first, loc, 0)
            tl.store(output + rank, loc, tiles < T)
            coarse = tl.where(blocks[None, :] != loc[:, None], coarse, float("-inf"))
            if KEEP_FIRST:
                has_first = has_first | (loc == 0)


@triton.jit
def _causal_routes(Q, Means, Route, Span, N: tl.constexpr, M: tl.constexpr, T: tl.constexpr, H: tl.constexpr,
                   KV: tl.constexpr, QB: tl.constexpr, QH: tl.constexpr, QT: tl.constexpr, R: tl.constexpr,
                   B: tl.constexpr, SR: tl.constexpr, TS: tl.constexpr, SB: tl.constexpr, D: tl.constexpr,
                   DOT_DIM: tl.constexpr, SLOTS: tl.constexpr, KEEP_FIRST: tl.constexpr,
                   PINNED: tl.constexpr, USE_SPAN: tl.constexpr, SPAN_FROM: tl.constexpr, GROUP_OFFSET: tl.constexpr,
                   PACKED_TOPK: tl.constexpr):
    # The branch is uniform inside each program. Specializing the dot width saves future work
    # without issuing a separate CUDA kernel launch for each range of query programs.
    group = tl.program_id(0)
    mean_stride: tl.constexpr = R * TS // B * SR
    if group < SB // (4 * mean_stride):
        _routes(Q, Means, Route, Span, N, M, T, H, KV, QB, QH, QT, R, B, SR, TS, SB // 4, D,
                DOT_DIM, SLOTS, KEEP_FIRST, PINNED, USE_SPAN, SPAN_FROM, GROUP_OFFSET, PACKED_TOPK)
    elif group < SB // (2 * mean_stride):
        _routes(Q, Means, Route, Span, N, M, T, H, KV, QB, QH, QT, R, B, SR, TS, SB // 2, D,
                DOT_DIM, SLOTS, KEEP_FIRST, PINNED, USE_SPAN, SPAN_FROM, GROUP_OFFSET, PACKED_TOPK)
    else:
        _routes(Q, Means, Route, Span, N, M, T, H, KV, QB, QH, QT, R, B, SR, TS, SB, D,
                DOT_DIM, SLOTS, KEEP_FIRST, PINNED, USE_SPAN, SPAN_FROM, GROUP_OFFSET, PACKED_TOPK)


@triton.jit
def _prefill(Q, K, V, Route, Out, N: tl.constexpr, T: tl.constexpr, H: tl.constexpr, KV: tl.constexpr,
             QB: tl.constexpr, QH: tl.constexpr, QT: tl.constexpr,
             KB: tl.constexpr, KH: tl.constexpr, KT: tl.constexpr,
             VB: tl.constexpr, VH: tl.constexpr, VT: tl.constexpr,
             B: tl.constexpr, TS: tl.constexpr, D: tl.constexpr, SLOTS: tl.constexpr, SCALE: tl.constexpr,
             SKIP_AT: tl.constexpr, SKIP_TILES: tl.constexpr, ROUTE_SHARE: tl.constexpr,
             Bounds, HAS_BOUNDS: tl.constexpr):
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if SKIP_TILES:
        tile += tl.where(tile >= SKIP_AT, SKIP_TILES, 0)
    if HAS_BOUNDS:
        start = tl.load(Bounds + 2 * batch)
        stop = tl.load(Bounds + 2 * batch + 1)
        if tile * TS >= stop:
            row = tile * TS + tl.arange(0, TS)
            dim = tl.arange(0, D)
            tl.store(Out + ((batch * N + row[:, None]) * H + head) * D + dim[None, :],
                     0, row[:, None] < N)
        elif (tile * TS < start) | ((tile + 1) * TS > stop):
            _prefill_tile(Q, K, V, Route, Out, tile, head, batch, N, T, H, KV, QB, QH, QT, KB, KH, KT,
                          VB, VH, VT, B, TS, D, SLOTS, SCALE, ROUTE_SHARE)
    else:
        _prefill_tile(Q, K, V, Route, Out, tile, head, batch, N, T, H, KV, QB, QH, QT, KB, KH, KT,
                      VB, VH, VT, B, TS, D, SLOTS, SCALE, ROUTE_SHARE)


@triton.jit
def _prefill_tile(Q, K, V, Route, Out, tile, head, batch,
                  N: tl.constexpr, T: tl.constexpr, H: tl.constexpr, KV: tl.constexpr,
                  QB: tl.constexpr, QH: tl.constexpr, QT: tl.constexpr,
                  KB: tl.constexpr, KH: tl.constexpr, KT: tl.constexpr,
                  VB: tl.constexpr, VH: tl.constexpr, VT: tl.constexpr,
                  B: tl.constexpr, TS: tl.constexpr, D: tl.constexpr, SLOTS: tl.constexpr,
                  SCALE: tl.constexpr, ROUTE_SHARE: tl.constexpr):
    qrow = tile * TS + tl.arange(0, TS)
    dims = tl.arange(0, D)
    kgroup = head // (H // KV)
    q = tl.load(Q + batch * QB + head * QH + qrow[:, None] * QT + dims[None, :], qrow[:, None] < N, 0)
    top = tl.full((TS,), float("-inf"), tl.float32)
    mass = tl.full((TS,), 0, tl.float32)
    total = tl.full((TS, D), 0, tl.float32)
    route_row = tile // ROUTE_SHARE
    for i in range(tl.minimum((tile * TS) // B + 1, SLOTS)):
        start = tl.load(Route + ((batch * H + head) * T + route_row) * SLOTS + i) * B
        tokens = start + tl.arange(0, B)
        k = tl.load(K + batch * KB + kgroup * KH + tokens[None, :] * KT + dims[:, None], tokens[None, :] < N, 0)
        value = tl.load(V + batch * VB + kgroup * VH + tokens[:, None] * VT + dims[None, :], tokens[:, None] < N, 0)
        score = tl.dot(q, k) * SCALE
        allowed = (tokens[None, :] <= qrow[:, None]) & (tokens[None, :] < N)
        score = tl.where(allowed, score, float("-inf"))
        new_top = tl.maximum(top, tl.max(score, axis=1))
        scale = tl.exp2(top - new_top)
        p = tl.exp2(score - new_top[:, None])
        mass = mass * scale + tl.sum(p, axis=1)
        total = tl.dot(p.to(tl.bfloat16), value, total * scale[:, None])
        top = new_top
    out = total / mass[:, None]
    tl.store(Out + ((batch * N + qrow[:, None]) * H + head) * D + dims[None, :], out, qrow[:, None] < N)


def _proxy_tiles(nmeans, groups, bucket, route_tile):
    full = max(16, triton.next_power_of_2(nmeans))
    if not bucket:
        yield 0, groups, full
        return
    # A program advances by 16 tiles of eligible prefix means.
    mean_stride = 16 * route_tile // GROUP
    start, tile = 0, min(mean_stride, full)
    while start < groups:
        stop = min(groups, max(1, tile // mean_stride))
        yield start, stop, tile
        start, tile = stop, tile * 2


def block_routes(q, k, *, keep_first=False, pinned=(), block_span=None, span_from=0, budget=BUDGET,
                 bucket_routes=False, local_proxy_tile=False, dispatch_proxy=False, packed_topk=False,
                 share_route=False):
    """Find the fixed-budget shortlist for every query tile and head."""
    assert q.is_cuda and q.dtype == k.dtype == torch.bfloat16
    assert q.size(0) == k.size(0) and q.shape[-2:] == k.shape[-2:]
    batch, heads, tokens, dim = q.shape
    kv = k.size(1)
    assert dim == HEAD_DIM and heads % kv == 0 and q.stride(-1) == k.stride(-1) == 1
    assert isinstance(budget, int) and 4 <= budget <= 16
    assert not local_proxy_tile or bucket_routes
    assert not dispatch_proxy or not bucket_routes
    assert len(pinned) <= budget-2 and tuple(sorted(set(pinned))) == pinned
    assert not pinned or (pinned[0] >= 0 and not keep_first)
    assert not packed_topk or (keep_first and not pinned and block_span is None and budget == BUDGET)
    if block_span is not None:
        # Each row gives an interval of at most budget minus three older blocks after block zero.
        assert keep_first and not pinned and block_span.shape == (batch, 2)
        assert block_span.device == q.device and block_span.dtype == torch.int32 and block_span.is_contiguous()
        assert 0 <= span_from < tokens and span_from % QUERY_TILE == 0
    assert not share_route or (keep_first and not pinned and block_span is None and budget == BUDGET
                               and not packed_topk)
    route_tile = BLOCK if share_route else QUERY_TILE
    nmeans = triton.cdiv(tokens, GROUP)
    ntiles = triton.cdiv(tokens, route_tile)
    means = torch.empty((batch, kv, nmeans, dim), device=q.device, dtype=q.dtype)
    route = torch.empty((batch, heads, ntiles, budget), device=q.device, dtype=torch.int32)
    _mean_keys[(nmeans, kv, batch)](k, means, tokens, nmeans, kv, *k.stride()[:3], GROUP, dim, num_warps=4)
    for start, stop, tile_size in _proxy_tiles(nmeans, triton.cdiv(ntiles, 16), bucket_routes, route_tile):
        # Split wide proxy dots along the head dimension to fit on-chip memory.
        proxy_width = tile_size if local_proxy_tile else nmeans
        dot_dim, stages = (32, 1) if proxy_width > 256 else (dim, 3)
        build = _causal_routes if dispatch_proxy and tile_size >= 128 else _routes
        build[(stop-start, heads, batch)](
            q, means, route, route if block_span is None else block_span, tokens, nmeans, ntiles, heads, kv, *q.stride()[:3],
            16, BLOCK, BLOCK // GROUP, route_tile, tile_size, dim, dot_dim, budget, keep_first, pinned,
            block_span is not None, span_from, start, packed_topk, num_warps=4, num_stages=stages,
        )
    return route


def block_attention(q, k, v, scaling=None, *, record_routes=False, keep_first=False, flash_queries=None, pinned=(),
                    block_span=None, span_from=0, budget=BUDGET, bucket_routes=False, local_proxy_tile=False,
                    dispatch_proxy=False, prefill_launch=None, packed_topk=False, share_route=False):
    """Construct proxies, shortlist blocks, and softmax over the retained token keys."""
    assert k.shape == v.shape and v.dtype == k.dtype and v.stride(-1) == 1
    route = block_routes(q, k, keep_first=keep_first, pinned=pinned, block_span=block_span, span_from=span_from,
                         budget=budget, bucket_routes=bucket_routes, local_proxy_tile=local_proxy_tile,
                         dispatch_proxy=dispatch_proxy, packed_topk=packed_topk, share_route=share_route)
    route_share = BLOCK // QUERY_TILE if share_route else 1
    out = _read_prefill(q, k, v, route, scaling, flash_queries, prefill_launch, route_share)
    return (out, route) if record_routes else out


def _read_prefill(q, k, v, route, scaling, flash_queries, prefill_launch, route_share, *, row_bounds=None):
    batch, heads, tokens, dim = q.shape
    kv, budget = k.size(1), route.size(-1)
    ntiles = triton.cdiv(tokens, QUERY_TILE)
    assert route.size(-2) == triton.cdiv(ntiles, route_share)
    scale = 1 / math.sqrt(dim) if scaling is None else scaling
    out = torch.empty((batch, tokens, heads, dim), device=q.device, dtype=q.dtype)
    skip_at, skip_tiles = ntiles, 0
    if row_bounds is not None:
        assert flash_queries is None and row_bounds.shape == (batch, 2)
        assert row_bounds.device == q.device and row_bounds.dtype == torch.int32 and row_bounds.is_contiguous()
    if flash_queries is not None:
        start, stop = flash_queries
        assert 0 <= start < stop <= tokens and (stop-start) < tokens
        assert start % QUERY_TILE == 0 and (stop == tokens or stop % QUERY_TILE == 0)
        skip_at = start // QUERY_TILE
        skip_tiles = triton.cdiv(stop, QUERY_TILE) - skip_at
    launch = {"num_warps": 4}
    if prefill_launch is not None:
        warps, stages = prefill_launch
        assert warps in (2,4,8) and stages in (1,2,3)
        launch.update(num_warps=warps, num_stages=stages)
    _prefill[(ntiles-skip_tiles, heads, batch)](
        q, k, v, route, out, tokens, route.size(-2), heads, kv, *q.stride()[:3], *k.stride()[:3], *v.stride()[:3],
        BLOCK, QUERY_TILE, dim, budget, scale * math.log2(math.e), skip_at, skip_tiles, route_share,
        route if row_bounds is None else row_bounds, row_bounds is not None, **launch,
    )
    if flash_queries is not None:
        from torch.nn.attention.bias import causal_lower_right

        rows = torch.nn.functional.scaled_dot_product_attention(
            q[:, :, start:stop], k[:, :, :stop], v[:, :, :stop],
            attn_mask=causal_lower_right(stop-start, stop), scale=scale, enable_gqa=heads != kv,
        )
        out[:, start:stop].copy_(rows.transpose(1, 2))
    return out
