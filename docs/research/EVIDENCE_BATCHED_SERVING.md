# Does the fixed second-pass gate preserve throughput in arrival batches?

The measured single-request gate halved median 8K latency but kept the two-forward tail. This follow-up holds the checkpoints, calibration, thresholds and 32-question timing sample fixed. Send the same requests in simultaneous groups of four or eight on HPG RTX PRO 6000. Compare a single calibrated batch, batched mirroring with both orders per request, and a batched first pass followed by a second batch containing only low-margin requests. Warm each branch, interleave its measurements and keep one arrival group in flight.

Report request-time p50 and p95, batched wall throughput, incremental peak allocation and decisions versus the archived batch-two logits. First-pass-only responses are available at the first-stage readback, and second-pass responses are available at the second-stage readback. The workload uses fixed, already tokenized GPU inputs. It represents simultaneous arrivals without a batching timeout or network queue. The fixed first-order assignment and 25th-percentile calibration cutoff are the same as the single-request timing benchmark. [Calibration and measured singleton timing](SINGLE_PRESENTATION_CALIBRATION.md)

## Measured HPG serving results

Across three seeds, measure 96 requests per runtime and arrival-group size, using the same 32-question sample in each seed. A request that finishes after the first batch can return before the smaller second batch. The table compares full mirrored scoring and the fixed margin gate. Throughput uses local prefill and readback wall time.

| Runtime | Simultaneous requests | Throughput, mirror → gate | Median request latency | P95 request latency | Peak incremental allocation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protected | 4 | 1.24 → 1.88 req/s | 3.23 → 1.62 s | 3.25 → 2.85 s | 7.28 → 3.64 GiB |
| Protected | 8 | 1.23 → 1.88 req/s | 6.49 → 3.24 s | 6.51 → 4.98 s | 14.57 → 7.29 GiB |
| Flash | 4 | 1.13 → 1.99 req/s | 3.54 → 1.78 s | 3.59 → 2.36 s | 7.28 → 3.64 GiB |
| Flash | 8 | 1.13 → 2.00 req/s | 7.08 → 3.54 s | 7.17 → 4.44 s | 14.57 → 7.29 GiB |

Compared with always mirroring at group size eight, throughput improved by 52.44% for protected and 77.50% for Flash. The corresponding p95 gains were 23.49% and 38.02%. The timing sample triggered a second pass on 31.25% of protected requests and 12.50% of Flash requests. The same-mode single forward produced 2.47 protected or 2.25 Flash requests/s at group size eight. In every runtime and group-size cell, all 96 measured gate and decision signs agreed with the archived logits. The timeout-free workload provides one synchronized arrival group at a time. The observed tail and throughput exclude client queues and network costs.

Jobs 53263626, 53266052 and 53267683 completed the six RTX PRO 6000 timing cells. [Allocation and timing summary](../../results/general_benchmarks_evidence_loss/batched-serving-summary.json) · [Original timings and decisions](../../results/general_benchmarks_evidence_loss/batched-serving-outcomes.json.gz) · [Benchmark implementation](../../scripts/benchmark_kam_evidence_batched_serving.py)

## In-place feed-forward retest

Use the frozen eight-request groups, the same three protected-trained adapters and the same protected and mixed-runtime fallback calibration. Interleave the separate and gate-reusing SwiGLU implementations within every group and policy. Time both waves and measure per-request p50 and p95, request throughput and incremental device allocation. Confirm exact paired fallback bits and decision margins before interpreting throughput. The existing workload supplies three warmed repeats per group. [Local fusion parity tests](EVIDENCE_SYSTEM_DIAGNOSTICS.md#reusing-the-gate-buffer)

All 96 paired decision margins and fallback bits agreed exactly for each of the three policies. The protected and mixed two-wave policies each reran 31.25% of requests.

| Policy | Requests/s, separate → reuse | Per-request p95, separate → reuse | Incremental peak, separate → reuse |
| --- | ---: | ---: | ---: |
| Mirror every request | 1.229 → 1.255 | 6.558 → 6.424 s | 14.57 → 12.07 GiB |
| Protected fallback | 1.872 → 1.909 | 4.978 → 4.881 s | 7.29 → 6.04 GiB |
| Flash fallback | 1.832 → 1.867 | 5.139 → 5.044 s | 7.29 → 6.04 GiB |

For these pretokenized arrival groups, the same implementation change improved throughput by about 2% and lowered incremental peak by about 17% under every policy. Peak is measured above each resident benchmark baseline. Jobs 53274861, 53281984 and 53282010 completed the three interleaved comparisons. [Timing and parity summary](../../results/general_benchmarks_evidence_loss/fused-serving-summary.json) · [Original timings](../../results/general_benchmarks_evidence_loss/fused-serving-outcomes.json.gz)
