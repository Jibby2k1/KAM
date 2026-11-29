# Should the low-margin fallback switch to Flash?

Use the already frozen calibrated protected reader for the first presentation and the same 25th-percentile fallback rule. The underlying checkpoint is the same protected-trained evidence-supervised model in both inference runtimes. Compare a second protected forward on the swapped order with a second Flash forward. Test Flash on both the same order and the swapped order. The same-order control isolates replacing the first prediction with a dense inference result. The swapped-order combination adds a normalized signed margin from each runtime.

Estimate each runtime's slot offset and median absolute centered score on the independent first HotpotQA calibration panel. Freeze both scalars by seed and width without labels. For the mixed-runtime swapped-order condition, divide each centered directional score by its own runtime scale and sum. Score the fresh 256-question 8K HotpotQA panel and the 128-question MuSiQue panel at 4K and 8K under uniformly randomized first order. All gated variants route exactly the same first-pass requests. Report the paired difference and the shared fallback count. Equal forward counts give a replay work comparison. A dense second pass has its own wall cost.

## Held-out replay

| Panel | Width | Flash second-pass rate | Protected swapped | Flash same order | Flash swapped |
| --- | --- | ---: | ---: | ---: | ---: |
| Fresh HotpotQA | 8K | 29.88% | 66.67% | 68.29% | **69.08%** |
| MuSiQue | 4K | 44.27% | 74.87% | **78.91%** | 78.65% |
| MuSiQue | 8K | 30.08% | 53.39% | 56.64% | **56.77%** |

Relative to the protected swapped second pass, the mixed Flash swapped score improved on all three panels and in all three measured seeds. Its mean paired gains were +2.41 points [0.65, 4.23] on fresh 8K HotpotQA, +3.78 [1.55, 6.17] on 4K MuSiQue, and +3.39 [1.03, 5.81] on 8K MuSiQue. The Flash same-order control also improved the two MuSiQue panels. Its fresh HotpotQA interval includes zero. The gain therefore does not depend entirely on mirroring, although the swapped condition is a useful fixed policy for timing.

The gated variants use the same first-pass scores and second-pass counts. The replay estimates retrieval at those counts. The mixed-runtime wall cost and tail need a separate live measurement. [Frozen replay results](../../results/general_benchmarks_evidence_loss/cross-runtime-fallback.json) · [Replay code](../../scripts/analyze_kam_cross_runtime_fallback.py)

## Live timing protocol

Use the same 32-question 8K timing sample and first-order assignment for all three protected-trained supervised seeds. Interleave protected swapped gating, Flash swapped gating, and always mirroring with protected batch-two prefill over three repeats per request. Include mode switching and both score readbacks in the wall interval. Report median and tail latency over per-request medians, actual fallback rate, and equality of branch decisions with the paired replay. The full replay's accuracy and the sampled live timing answer separate questions.

## Measured single-request result

All three RTX PRO 6000 timing jobs completed. The protected-first gate sent the same 30 of 96 sample requests to a second pass with either fallback runtime. Every live branch and decision sign matched the archive over all sampled modes.

| Policy | Mean | P50 | P95 |
| --- | ---: | ---: | ---: |
| Always mirror, protected | 815.46 ms | 817.77 ms | 820.23 ms |
| Protected swapped fallback | 540.12 ms | 413.55 ms | 827.02 ms |
| Flash swapped fallback | 553.05 ms | 413.67 ms | 868.45 ms |

The mixed fallback kept the protected gate's median and increased its p95 by 5.01%. Mean latency increased by 2.40% compared with the protected fallback and decreased 32.18% compared with full protected mirroring. The separate full-panel replay gives the accuracy improvement at a fixed fallback count, together with its paired uncertainty. Test mixed fallbacks in simultaneous groups before generalizing the batch-one tail result to serving under concurrency.

Jobs 53266052 and 53263626 produced these measurements. [Timing summary](../../results/general_benchmarks_evidence_loss/cross-runtime-timing-summary.json) · [Original timing receipts](../../results/general_benchmarks_evidence_loss/cross-runtime-timing-outcomes.json.gz) · [Benchmark implementation](../../scripts/benchmark_kam_cross_runtime_fallback.py)

## Mixed-runtime batch protocol

Use the same three protected-trained checkpoints, 32 sampled questions, first orders and fixed thresholds. Compare always protected mirroring, protected swaps gated by the first batch, and Flash swaps gated by the same first batch. Use the independently frozen runtime offsets and scales from the single-request comparison. Warm every realized first- and second-wave shape, then interleave three repetitions per group. Keep only the selected rows in the fallback batch and verify both gate membership and decision signs against the archive. Report requests per second, median and p95 latency, and incremental allocated memory at simultaneous group sizes four and eight.

## Measured mixed-runtime batching

The same 31.25% of timed requests took a second pass under both gates. All 96 gate choices and all 96 decision signs per policy and arrival-group size matched their archive references.

| 8K arrival group | Policy | Requests/s | P50 | P95 | Peak incremental allocation |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 | Always mirror, protected | 1.23 | 3.25 s | 3.28 s | 7.28 GiB |
| 4 | Protected swapped fallback | 1.86 | 1.63 s | 2.86 s | 3.64 GiB |
| 4 | Flash swapped fallback | 1.82 | 1.63 s | 2.98 s | 3.64 GiB |
| 8 | Always mirror, protected | 1.23 | 6.51 s | 6.56 s | 14.57 GiB |
| 8 | Protected swapped fallback | 1.87 | 3.25 s | 5.03 s | 7.29 GiB |
| 8 | Flash swapped fallback | 1.83 | 3.25 s | 5.19 s | 7.29 GiB |

In groups of eight, the Flash fallback cost 2.21% throughput and 3.16% p95 relative to the protected fallback. Both gates improved throughput and tail latency relative to full protected mirroring. The separate paired accuracy replay estimates the benefit of that Flash pass. These results include runtime switching, prefill and score readback for one simultaneous group. They use already tokenized device inputs.

Jobs 53267683 and 53266052 produced the three RTX PRO 6000 receipts. [Paired timing summary](../../results/general_benchmarks_evidence_loss/mixed-batched-serving-summary.json) · [Original timing data](../../results/general_benchmarks_evidence_loss/mixed-batched-serving-outcomes.json.gz)
