# Can both query tiles share their block's shortlist?

The protected kernel computes a new route for the first token of each 32-token query tile. Both tiles in a 64-token block have the same eligible older blocks. Reuse the first tile's shortlist for the second tile while keeping the 32-token exact read, causal token mask, eight-block budget and checkpoint fixed. For complete blocks this halves the logical proxy score count. At 8K it changes 64,008 scores per head to 32,004. The computation still grows quadratically with context length. [Routing work](RoutingWork.lean) · [Prefix specification](PrefixRouting.lean)

## Frozen HPG comparison

Run the standard tuned launches at batch sizes one and four and contexts 4K and 8K. Before timing, require the shared route table to equal every other row of the original 32-token route table. Require all BF16 read values to match the original read launched with the explicitly expanded shared table. Test random values, tied scores, ragged widths and a context with few eligible blocks. Separately change and truncate each synthetic suffix and require bitwise agreement on the shared reader's unaffected prefix.

Keep the route construction, shortlist lookup and the complete model in the timed workload. Report synchronized median and p95 wall time and incremental allocated memory, comparing original tile-32 routes, shared tile-64 routes and Flash where applicable. Hold computation and parameters outside the routing policy fixed. Use 31 interleaved synthetic repeats and 21 full-model repeats. The practical speed gate is at least 1% faster 4×8K median full prefill than tuned tile-32 routing.

After all four timing workers pass the implementation checks, evaluate the same three protected evidence checkpoints under all three inference policies. Score the 128-question native MuSiQue challenge and the 23-book PG-19 holdout at 4K and 8K, and the fresh 256-question HotpotQA endpoint panel at 8K. The primary 8K quality gate requires both retrieval contrasts against tuned tile-32 to have paired 95% lower bounds above −3 points and the mean PG-19 perplexity increase to stay within 1%. Give linkage cohorts separately. The checkpoints learned with tile-32 routing. A gate miss measures this inference change without retraining.

## Matched HPG results

All four shapes passed the shared-table, explicit expansion and BF16 prefix checks. The two central shape receipts had swapped output names during the initial run, and the corrected jobs reran those cells with exact shape checks. Three paired checkpoint evaluations scored the same frozen inputs under all readers.

| Shape | Tuned tile-32 p50 | Shared tile-64 p50 | Flash p50 |
| --- | ---: | ---: | ---: |
| 1 × 4K | 185.76 ms | 185.71 ms | 195.60 ms |
| 1 × 8K | 406.02 ms | 406.02 ms | 450.53 ms |
| 4 × 4K | 800.37 ms | 800.11 ms | 831.35 ms |
| 4 × 8K | 1,605.02 ms | 1,603.09 ms | 1,767.20 ms |

At 4×8K, proxy construction and route selection alone took 0.1112 → 0.0930 ms and the isolated complete sparse reader 1.6751 → 1.6574 ms. Full-model p50 fell 0.12%, below the prespecified 1% target. Full-model peak incremental allocation was 3.64 GiB for all three policies in the largest cell.

| 8K endpoint or language panel | Tuned tile-32 | Shared tile-64 | Flash on same fits | Shared minus tuned |
| --- | ---: | ---: | ---: | ---: |
| Native MuSiQue challenge, 128 | 54.95% | 57.55% | 66.67% | +2.60 points [−3.06, +8.58] |
| Fresh HotpotQA, 256 | 67.58% | 67.45% | 78.39% | −0.13 points [−3.91, +3.65] |
| PG-19, 23 books | 11.9220 | 12.0184 | 10.4973 | +0.81% PPL |

The 8K PG-19 gate passed, and both joint accuracy noninferiority intervals missed the −3-point lower bound. At 4K, native protected accuracy was 77.60% → 77.86% and perplexity 11.8435 → 11.9800. On 8K HotpotQA, linked accuracy rose from 56.77% to 60.16%, and unlinked accuracy fell from 78.39% to 74.74%. Preserve the tuned tile-32 route as the measured reference. [All strata and p95 timings](../../results/general_benchmarks_evidence_loss/shared-route-summary.json) · [Hashed outcomes](../../results/general_benchmarks_evidence_loss/shared-route-outcomes.json.gz)
