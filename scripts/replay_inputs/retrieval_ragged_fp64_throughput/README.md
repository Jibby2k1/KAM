# Full-matrix retrieval likelihood on CPU and RTX

The experiments time a complete FP64 objective and gradient at the host optimizer boundary. The loss is mean-positive log-softmax with a ridge on all 384×384 trainable coefficients. Each layout consumes identical query and candidate features, input lengths and positive supports. The data are generated at realistic list sizes. Every native-equivalent candidate remains present. GPU timing synchronizes the matrix upload and the complete 1.180 MB gradient return.

## Measured warm objective calls

| Study and device | Queries | Source-order batches of 32 | Length buckets, batches of 32 | One batch per length bucket |
| --- | ---: | ---: | ---: | ---: |
| E465 · HPG CPU, four threads | 1,024 | 40.52 ms | **29.38 ms** | — |
| E465 · HPG CPU, four threads | 5,600 | 203.68 ms | **142.79 ms** | — |
| E465 · RTX PRO 6000 | 1,024 | 8.86 ms | 9.86 ms | — |
| E465 · RTX PRO 6000 | 5,600 | 46.35 ms | 46.93 ms | — |
| E473 · RTX PRO 6000 | 1,024 | 8.88 ms | 9.88 ms | **2.95 ms** |
| E473 · RTX PRO 6000 | 5,600 | 46.83 ms | 47.47 ms | **5.41 ms** |

Padding-aware 32-row buckets are **1.38× / 1.42×** faster on CPU and slightly slower on RTX in the first comparison. At 5,600 queries, the RTX cache and scoped workspace fall from **2.046 to 1.101 GB**. The separate RTX follow-up groups each length into one rectangular batch, changing **178 to 9** launches of the inner scoring and gradient sequence at 5,600 queries while keeping identical physical slots. It reaches **3.01× / 8.66×** paired median speedup over source-order padding at 1,024 and 5,600 queries and is faster in every one of 12 paired rounds at both sizes. Its 5,600-query scoped cache/workspace is **1.105 GB**. Host packing and initial upload in that large run take 92.2 and 40.2 ms for grouped, compared with 120.7 and 100.1 ms for source order. They are reported separately from the warmed solver calls.

The largest grouped relative gradient discrepancy from the original source-order path is **6.72×10⁻¹⁶**. All reported loss differences for the wide benchmark are zero in the recorded FP64 arithmetic. A slow independent per-list fixture and a near-stationary control pass before any timing. The timings measure the generated callback. They exclude optimizer iteration count, original corpus encoding, model quality and inference serving. Reduced dispatch counts are a property of the implementation. The two timings do not determine the GPU kernel or transfer share of the gain.

## Reproduction

The CPU and first RTX jobs **53890865/53890866** completed in 20 and 12 scheduled seconds. The grouped RTX follow-up **53891554** completed in 11. GPU work uses the Joel Harley allocation. [Original timing protocol](source-e465/PROSPECTIVE_E465.md) · [Grouped follow-up protocol](source-e473/PROSPECTIVE_E473.md) · [CPU receipt](receipts/e465-cpu.safe.json) · [Original RTX receipt](receipts/e465-rtx.safe.json) · [Grouped RTX receipt](receipts/e473-rtx.safe.json)
