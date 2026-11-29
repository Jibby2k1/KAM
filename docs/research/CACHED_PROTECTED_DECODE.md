# Can the prefill shortlist policy carry over to cached decoding?

The protected prefill currently expects a full query sequence. A cached decoder can retain each completed 16-key mean and the route for the current 32-token query tile. Append one key and value, update a mean only when its group completes, and refresh the route only when entering a new query tile. Reuse the prefill score reduction and preserve the original dot shape and within-tile lane for the masked softmax read. The current, preceding, and first blocks retain their original rules. [Prefix and route specification](PrefixRouting.lean)

Use HPG RTX PRO 6000 at batch one and four and widths 4,096 and 8,192. Compare the prototype against the exact unchanged BF16 prefill rows on a fixed Gaussian fixture, an all-tied route fixture and real layer-24 query, key and value tensors. The real vectors come from one frozen evidence-adapted checkpoint on audited input tokens. Compare the final 64 rows from an aligned initial prefix, and separately start 11 tokens inside the first tile. Require exact equality of every stored route index and output value across all shapes and inputs before reporting timings for that shape.

The measured unit is single-layer cache maintenance and read, including key/value writes, group-mean updates, tile refresh, lookup, and output. Compare against forced Flash SDPA with grouped-query attention and an equal preallocated key/value history. Time 17 interleaved 64-step traces, report wall and CUDA medians and p95, and account for both resident extra proxy/route storage and peak allocation. Measure initial mean construction separately. At 4×8K, the engineering target is at least a 5% synchronized wall-median improvement. The traces use a pre-recorded sequence of exact projected states. Full autoregressive generation latency and output equivalence would require an integrated model test.

## HPG fidelity and latency

All 14,376,960 BF16 output values and 898,560 route-index checks matched the original full prefill on the three source types at both starting positions. The measurements include whole 64-step traces. The GPU timing and memory receipts pin the source hashes of both readers.

| Batch and width | Flash p50 / p95 | Protected p50 / p95 | Wall p50 reduction | Extra protected resident storage |
| --- | ---: | ---: | ---: | ---: |
| 1 × 4K | 1.813 / 1.824 ms | 1.556 / 1.573 ms | 14.20% | 0.63 MiB |
| 4 × 4K | 1.859 / 1.882 ms | 1.537 / 1.554 ms | 17.29% | 2.53 MiB |
| 1 × 8K | 1.800 / 1.812 ms | 1.531 / 1.549 ms | 14.94% | 1.26 MiB |
| 4 × 8K | 3.186 / 3.193 ms | 1.548 / 1.566 ms | 51.43% | 5.03 MiB |

The 4×8K shape met the locked layer-level latency target. Both arms stored 128 MiB of key/value history for the single layer. Complete-group mean initialization cost 0.074 ms. The protected trace reuses a preallocated output and observed zero additional PyTorch allocation above its resident buffers. The model-level comparison must account for per-layer execution, residual attention, output projection and full reader state. [Matched timing and gate](../../results/general_benchmarks_evidence_loss/cached-decode-summary.json) · [Original numeric receipts](../../results/general_benchmarks_evidence_loss/cached-decode-outcomes.json.gz) · [Benchmark](../../scripts/benchmark_kam_cached_protected_decode.py) · [Summarizer](../../scripts/summarize_kam_cached_protected_decode.py)
