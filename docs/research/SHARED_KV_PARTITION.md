# Can both mirrored suffixes share one physical KV prefix?

The forked-cache implementation computes the context once and copies its stored keys and values into two rows. A second implementation can keep one physical prefix and compute two attention partitions for each short continuation. Every suffix query can attend to all shared prefix keys. Its remaining causal keys come from its own suffix. Merge the two normalized output vectors using the softmax of their log normalizers. [Original cache benchmark](SHARED_PREFIX_MIRRORING.md) · [Exact merge and log-gap identity](SoftmaxStability.lean)

Use the same frozen 32 long-context MuSiQue records and exact 4K and 8K slot-mapping prompts for a mechanism comparison. Implement a prefix Flash read for the two suffix query sets concatenated on their query dimension and a separate causal Flash read for each suffix. Combine in float32 and cast to the model dtype before the output projection. Use the same absolute rotary positions as full prefill. Keep the physical prefix keys and values unchanged for both continuations. First compare the merge with an independent float32 masked reference over random group-query inputs. Report the maximum absolute error and ensure that the two suffixes never read each other's keys.

Time batched Flash, copied KV, and physical shared KV on each eligible GPU. Measure batch-one dual scoring p50/p95, peak allocated bytes, pooled choice parity including ties, and error in the two A/B logit margins. Include allocation, packing, state update, and score readback. Advance if physical sharing preserves all pooled decisions on the 8K panel, reduces incremental peak allocation by at least 10% versus copying, and improves paired 8K time by at least 5% versus copying without losing the batched speed advantage. The numerical proof concerns exact arithmetic. The device replay measures the actual floating-point implementation. [Runner](../../scripts/benchmark_kam_shared_kv_partition.py)


## Matched HiPerGator timings

| GPU | Tokens | Batched Flash p50 | Copied KV p50 | Physical shared KV p50 | Shared versus copied paired time gain | Shared versus copied peak reduction | Exact pooled decisions including ties |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | 4,096 | 420.4 ms | 227.2 ms | 212.8 ms | 6.37% | 15.64% | 93/96 |
| RTX PRO 6000 | 8,192 | 890.2 ms | 498.3 ms | 467.8 ms | 6.15% | 15.37% | 96/96 |
| L4 | 4,096 | 2,562.5 ms | 1,418.1 ms | 1,357.4 ms | 4.31% | 15.64% | 93/96 |
| L4 | 8,192 | 5,461.1 ms | 2,942.6 ms | 2,811.8 ms | 4.45% | 15.37% | 96/96 |

The RTX 8K result passed all preregistered gates. The L4 8K run matched all decisions and met the memory gate, with a 4.45% paired gain against the 5% time target. At 8K incremental peak allocation was 1.82 GiB for batched Flash, 2.25 GiB for copied KV and 1.91 GiB for shared KV. The memory saving is relative to physical copies. At 4K, the same question shifted between a tie and a winner on each device and repeated the same discrepancy on all three timings. It was a reference tie on RTX and a shared-KV tie on L4. All 32 questions matched at 8K on both devices across three repeats. The outputs can still differ numerically. The maximum 8K A/B logit error was 0.25 in both shared-KV runs. [Numeric summary](../../results/nonlinear_qk_evidence_binding/shared-kv-summary.json) · [Original receipts](../../results/nonlinear_qk_evidence_binding/shared-kv-outcomes.json.gz) · [Scheduler record](../../results/nonlinear_qk_evidence_binding/shared-kv-scheduling.txt)

The fused partition audit matched the FP32 reference within absolute error 0.00045 at 8,192 prefix tokens and preserved one branch bitwise after changing the other. The measured device results use one dual-order request per batch and reuse the same natural questions and length-matched filler as the initial forked-cache test.
