# Exact batch-one GTR query embedding cache

The benchmark replayed 724 blind authored-wording requests in cutoff order and fixed opaque order within each cutoff. Both arms used the same warm candidate embeddings and returned full dense and hybrid rankings. The cache key includes the exact tokenizer input and the pinned batch-one numeric configuration.

An LRU capped at 256 entries hit 509 times with no evictions. There were 215 unique query texts, using 660,480 bytes of stored FP32 embedding values before cache metadata. The count-only 64-entry control hit 326 times. Wording was repeated across paired cutoffs, so these hit rates describe this replay stream.

The three paired Mac GPU runs took 11.81–13.06 seconds without query caching and 3.53–3.86 seconds with caching. The median paired reduction in summed synchronized request time was 70.5%. Median hit latency was 0.395–0.418 ms and median miss latency was 14.57–15.50 ms across repeats. Cold candidate encoding is reported separately.

Every request reproduced its batch-one query embedding, dense and fused scores, and full ranks bit for bit in all three comparisons. Each arm also matched all 724 earlier depth-128 rankings in both tracks. A separate CPU check recomputed parity from sealed digests and verified the reported timing ratios.

```sh
python3.11 -B scripts/replay_inputs/debian_balanced_query_embedding_lru/verify_public.py
```

The publication contains the exact runner, numerical and replay locks, measured aggregates and verification receipts. It includes no cue strings, candidate IDs, rank rows, embedding tensors or labels.

[Timed results and fidelity](../../../results/general_benchmarks_evidence_loss/ld-debian-balanced-query-embedding-lru.json) · [Original frozen GTR](../debian_balanced_store_dense_scout/README.md)
