# Test a near-tie fallback on independent mirrored requests

Physical shared KV passed the original 8K decision check on two devices and produced one unique disagreement between a tie and a strict pooled choice at 4K. Use the same two-order score, compute the absolute pooled margin from the shared KV path and use batched Flash only at or inside an error envelope. Learn the envelope using the original receipts only. For each device and length, take the maximum observed approximate-to-reference pooled error and add 0.0625 logits. Seal those four numbers before scoring. [Original timing and fidelity](SHARED_KV_PARTITION.md#matched-hipergator-timings)

If both order-specific errors are bounded, their sum divided by two bounds the pooled error. If the approximate margin has magnitude greater than that bound, its sign equals the reference's sign. At the exact boundary, an allowable reference score can be zero. The measured envelope does not imply a pointwise floating-point bound for new inputs. The fresh replay directly counts erroneous acceptances and includes ties. [Lean half-gap and sharp-guard proofs](AnswerOrder.lean)

Freeze separate 64-question MuSiQue and 64-question HotpotQA groups using existing registered candidate sources. Exclude the original calibration IDs and their annotated and foil titles, avoid title reuse between the two new corpus groups, and reuse the exact 4K and 8K context-length construction. The text and candidate order within each pair remain identical until the final slot mapping. Freeze the signed input and outcome schemas before test. Run ordinary batched Flash and guarded physical shared KV on RTX PRO 6000 and L4. The guarded timing includes the proposal, host-side margin check, and any full rerun. Alternate timing order between questions. Measure one fully prefilled request per device, length and question after warmup, with no cross-request resident cache.

For each of the four GPU and length combinations, require all 128 pooled decisions to match, at least 30% paired median latency reduction and at least 25% p95 reduction against batched Flash, with fallback on no more than 20% of requests. Report each corpus separately and the largest new approximation error regardless of fallback. This inference policy concerns mirrored decisions under the measured workload and does not guarantee token-sequence parity or serving accuracy under other prompt layouts.


## Independent HiPerGator results

All 128 pooled decisions matched the batched reference in each device/width cell. The match held separately on each 64-question corpus. The four cells passed the prespecified timing and fallback gates. Only five of 512 device-width requests invoked the guarded rerun. All five already had the same proposed decision as their batched reference. [Full numeric results](../../results/nonlinear_qk_evidence_binding/guarded-kv-summary.json) · [Original receipts](../../results/nonlinear_qk_evidence_binding/guarded-kv-outcomes.json.gz) · [Scheduler record](../../results/nonlinear_qk_evidence_binding/guarded-kv-scheduling.txt)

| GPU | Total tokens | Batched p50 | Guarded p50 | Paired median saved | Relative p95 saved | Fallback | Exact decisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | 4,096 | 417.9 ms | 212.1 ms | 49.23% | 48.96% | 1/128 | 128/128 |
| RTX PRO 6000 | 8,192 | 875.3 ms | 462.9 ms | 47.10% | 47.22% | 2/128 | 128/128 |
| L4 | 4,096 | 2,571.0 ms | 1,357.1 ms | 47.27% | 47.01% | 0/128 | 128/128 |
| L4 | 8,192 | 5,471.7 ms | 2,819.2 ms | 48.54% | 48.49% | 2/128 | 128/128 |

The largest new absolute pooled score error on L4 at 4K was **0.375**, above its frozen **0.1875** envelope. The sign stayed unchanged. The replay establishes agreement on these data and invalidates treating the fitted envelope as a pointwise error certificate. Since every proposal already agreed, this replay did not observe a corrected disagreement. It establishes the latency of using the guard, including its reruns.
