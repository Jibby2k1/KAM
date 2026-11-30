# Can low-bit scores certify the mass a shortlist keeps?

The compact key-summary bound certified zero real rows at 95% retained mass in a previous SmolLM2 audit. Replace the shared range for a key group with an individual score estimate from its quantized key. This changes the certificate's computation and storage. It still scans the reconstructed scores for every omitted key. [Prior real-state audit](PRETRAINED_MASS_CERTIFICATE.md)

With approximate query and key vectors $\hat q,\hat k$, the exact dot product differs from the approximate one by

$$
\langle q,k\rangle-\langle\hat q,\hat k\rangle
=\langle q-\hat q,k\rangle+\langle\hat q,k-\hat k\rangle .
$$

Cauchy–Schwarz gives one residual bound. Swapping the order of reconstruction gives another. Use their minimum, divided by the usual head scale denominator. Exponentiating each outward score interval bounds its contribution to the denominator. Adding the lower retained contributions and the upper omitted contributions gives a conservative retained fraction. The same intervals certify the exact top four when every retained lower bound exceeds every omitted upper bound. [Residual and mass proofs](BlockMassCertificate.lean)

## Real-state audit on two corpora

Use first-decision states from the three frozen Llama checkpoints and the real protected eight-block route on **16 full QASPER articles and 16 full Natural Questions articles**. Balance 2K–4K and 4K–8K input lengths, along with supported and native-null questions. Each article contributes queries at one quarter, one half, three quarters, and the final prompt position. Measure all 32 layers and 32 query heads. The 196,608 sampled rows per corpus include repeated checkpoints from the same articles. [Frozen case commitments](../../results/general_benchmarks_evidence_loss/quantized-mass-manifest.json) · [GPU audit](../../scripts/audit_kam_quantized_mass.py)

Quantize with one scale per vector and use reconstructed norms, residuals, scores, and exponentials in FP64 for the audit. Compare quantizing just the keys with quantizing both queries and keys. Verify that each observed logit error lies inside its bound within the numerical tolerance, and that all certified top-four sets match the exact causal set.

| Corpus | True 95%-mass rows | Key INT8 certificate, exact retained / both sides bounded | Query and key INT8 certificate, exact retained / both sides bounded | Exact top four certified with both INT8 |
| --- | ---: | ---: | ---: | ---: |
| QASPER | 76,673 / 196,608 | 85.62% / 78.89% | **70.67% / 58.97%** | 3.75% |
| Natural Questions | 93,383 / 196,608 | 87.74% / 82.16% | **74.73% / 64.11%** | 3.89% |

Certificate coverage in the middle columns is the proportion of the true 95%-mass rows. Both INT4 vectors certified zero at 95% when both mass sums used bounds. With both INT8 vectors, the approximate top-four set matched around 94% of all rows, while strict interval certification was much less frequent. Retaining 95% attention mass is weaker than preserving the generated tokens. [Exact counts by context position](../../results/general_benchmarks_evidence_loss/quantized-mass-summary.json) · [Original device receipts](../../results/general_benchmarks_evidence_loss/quantized-mass-outcomes.json.gz)

## Fused INT8 timing on HiPerGator

A tensor-core INT8 scan formed the score intervals and reduced the retained and omitted sums in FP32. Timing used the final 32 queries, eight of the frozen QASPER papers in two batches of four, Llama layers 0, 15 and 31, and checkpoint 731201. Flash used the same projected queries, keys, values and causal boundaries. Report the median of the three layer-specific CUDA-event medians. Each cell used 24 timed measurements after warmup. [Benchmark implementation](../../scripts/benchmark_kam_int8_mass_scan.py) · [HiPerGator receipts](../../results/general_benchmarks_evidence_loss/int8-mass-scan-scheduling.txt)

| GPU and prompt lengths | Flash ready | Flash with packing | INT8 ready | INT8 with query quantization | INT8 with both quantized and routes built | Certified of all rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000, 2,649–3,616 | 141 µs | 165 µs | 48 µs | 52 µs | 267 µs | 16.89% |
| RTX PRO 6000, 5,818–6,451 | 243 µs | 375 µs | 82 µs | 89 µs | 458 µs | 6.88% |
| L4, 2,649–3,616 | 253 µs | 618 µs | 216 µs | 229 µs | 1,401 µs | 16.82% |
| L4, 5,818–6,451 | 558 µs | 1,401 µs | 328 µs | 370 µs | 2,293 µs | 6.98% |

The scan falsely certified zero of 49,152 audited rows against the direct FP64 logits. It certified 42.08% of the high-mass RTX rows and 42.06% of the high-mass L4 rows on this final-query panel. The full scan with preprocessing took longer than Flash with packing in all four comparisons, before either a sparse value read or dense fallback. With resident key codes and routes, query quantization plus the scan alone cost 37% of the ready Flash read on RTX. Even under a simple per-row linear cost model with free sparse reads and fallback scheduling, the observed 7–17% certified fraction would recover less work than this scan costs. The numerical results test a floating-point implementation with a cushion against these inputs. The Lean bounds apply to real-valued intervals. [Timings and counts](../../results/general_benchmarks_evidence_loss/int8-mass-scan-summary.json) · [Original device receipts](../../results/general_benchmarks_evidence_loss/int8-mass-scan-outcomes.json.gz)

## Can a partial dot product stop before the full width?

Keep complete rotary dimension pairs and divide the 128 coordinates into four groups of 32. At a partial scan, the known dot product covers the scored groups. The remaining error is at most the sum of query norm times key norm over the unscored groups, divided by the usual attention scale denominator. Intersect intervals as each group is scored. Lower retained and upper omitted sums can certify at least 95% mass. The reverse bounds can certify below 95% and send the row straight to Flash. [Partial group and rejection proofs](BlockMassCertificate.lean)

Use all 32 layers and three checkpoints on the first and last four frozen papers by length in each corpus. Audit the last 32 prompt queries. Compare high-frequency first, low-frequency first and the largest query-group norm first, with the latter order shared across the query rows of a head. Check each interval and accept/reject decision against the direct FP64 score. Track the earliest sufficient group count per row, then account for physical tiles using the slowest query in each tile. Consider implementing a kernel only if the half-width scan certifies at least half the true 95%-mass rows and the tile estimate saves at least 30% of coordinate-by-key work. This model counts score work and leaves dispatch, memory and the subsequent value read for a later benchmark. [Frozen paper panel](../../results/general_benchmarks_evidence_loss/quantized-mass-manifest.json) · [Progressive audit](../../scripts/audit_kam_progressive_mass.py)

### Partial-score results on real Llama states

Low rotary frequencies first gave the largest estimated work reduction in both corpora. The half-width stages could already reject some rows. Nearly every physical head tile still had a query that needed more work.

| Corpus | Query-head rows | True 95%-mass rows | True rows certified by 64 coordinates | Estimated score work saved per row | Estimated score work saved by physical tile |
| --- | ---: | ---: | ---: | ---: | ---: |
| QASPER | 786,432 | 271,660 | 653 (0.24%) | 8.61% | 1.48% |
| Natural Questions | 786,432 | 360,692 | 1,519 (0.42%) | 6.67% | 1.16% |

Every accept and reject matched the FP64 check on all audited stages. Both hardware-development gates missed. The gap between row and tile work shows how heterogeneous completion erodes the benefit of early stopping even before dispatch and value reads. Use these bounds as diagnostics for route geometry. [Stage counts and work model](../../results/general_benchmarks_evidence_loss/progressive-mass-summary.json) · [Original GPU receipts](../../results/general_benchmarks_evidence_loss/progressive-mass-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/progressive-mass-scheduling.txt)
