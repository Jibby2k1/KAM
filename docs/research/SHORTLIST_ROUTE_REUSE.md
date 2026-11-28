# How often can two query tiles reuse a gathered shortlist?

On pretrained SmolLM2, perfect reuse of identical routes would remove 11.24% of query-head gather requests when query heads share a key–value head. Reuse within a single query head would remove 2.55%. Partial route overlap is much more frequent.

## Match the route and the key bank

Use sixteen 4,096-token PG-19 windows, all 30 layers and nine query heads from the fixed SmolLM2-135M audit. Each prunable 32-query tile gets the protected eight-block route. A materialized key/value list is reusable if it has the same sorted block set and the same key–value head. Current-block causal masks still apply at each query. Different routes can share individual blocks even when the complete gathered list differs.

| Measured quantity | Count or share |
| --- | ---: |
| Prunable query-head tiles | 483,840 |
| Distinct lists within each query head | 471,504 |
| Distinct lists after sharing across query heads in each key–value group | 429,452 |
| Same-block adjacent tile pairs with identical complete lists | 12,336 / 241,920 (5.10%) |
| Mean flexible slots shared by the two tiles within one block | 2.87 / 5 |
| Mean total blocks shared by successive tiles, including across block boundaries | 5.59 / 8 |

Even a perfect cache of complete lists misses the 25% reuse target. The highest layer-level reuse was 19.77%. The counts exclude any cost to build and query a cache. They use frozen dense states and this single checkpoint. [Shared fixtures and checkpoint](OMITTED_BLOCK_SUMMARIES.md) · [Per-book and per-layer counts](../../results/general_benchmarks_pretrained_sparse_local/route-reuse.json)

## Why direct block reads matter

An implementation that explicitly gathers K and V once per prunable query–head tile can copy the same blocks repeatedly. With 32 heads, 64 coordinates, eight blocks of 64 tokens and BF16, the two gathered lists together hold 128 KiB per query–head tile. The first 512 causal tokens use native dense attention. At 4K the remaining 112 tiles per head materialize 448 MiB of gathered values and keys per layer, compared with 32 MiB for the original K and V arrays. At 8K it is 960 MiB versus 64 MiB. These are accumulated tensor sizes at the reference shapes. They leave allocator peak, cache hits and measured device traffic unspecified.

Complete-list deduplication trades that copying for a cache with limited savings. The observed block overlap favors reading selected blocks through their indices in a fused kernel. It also motivates testing partial reuse within a block where multiple query tiles access a shared K/V bank. The earlier HPG Triton implementation uses these direct reads. Its end-to-end timings still need a component breakdown at native variable widths. [Exact HPG kernel tuning](SPARSE_KERNEL_TUNING.md)

[Route audit code](../../scripts/audit_kam_route_reuse.py)
