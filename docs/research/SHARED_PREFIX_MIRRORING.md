# Reuse the common context when mirroring candidate labels

Continuous mirrored scoring needs both candidate-relative margins. The same passages can retain their original document numbers if the short final instruction maps them to A and B in opposite ways. Both presentations then share the long evidence prefix. This experiment uses the same prompts for all runtime comparisons. It tests a different presentation from moving passages into A/B slots. [Why pooling must come before a hard choice](EVIDENCE_BINDING_CONTEXTUAL_CONTROL.md#what-changes-when-the-margins-are-combined-first)

Use a deterministic 32-question subset of the existing long-context MuSiQue retrieval cohort. Include the annotated first passage and two endpoint candidates under constant numbered headings. Freeze two exactly 4,096-token and two exactly 8,192-token versions of each question. All context inside a length pair is identical through the common prefix. Each suffix has the same token count and assigns the two document numbers to opposite slots. Evaluate untouched Llama 3 8B Instruct on RTX PRO 6000 and L4 where capacity permits.

- **Batched full prefill.** Score both complete prompts together, using the checkpoint's ordinary SDPA runtime.
- **Serial full prefill.** Score those same prompts individually.
- **Forked cache.** Prefill the identical context once, repeat its key/value cache into the two batch rows, and evaluate both short suffixes in one continuation. Include the entire cache allocation and copy, suffix update, and score readout in the timing. [Transformers KV cache](https://huggingface.co/docs/transformers/main/kv_cache) · [PyTorch attention backends](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

Compare p50 and p95 wall time, paired median time change, peak allocated memory above the loaded checkpoint, and choice parity including ties. Report also both single-order logits and pooled-score error. The timed interval begins after tokenization and transfer, with warm model kernels but no prior KV prefix resident. Inspect a representative PyTorch trace on each device to record the attention operators actually selected. The compute saving in exact causal dot work is one copy of the prefix prefill. Finite-precision arithmetic still needs measurement. Advance this version if it preserves every pooled choice against batched prefill and saves at least 20% paired median prefill time at 8K. This is a reused natural retrieval panel with length-controlled filler for systems benchmarking. [Exact work count](ResponseTailWindow.lean) · [Reproducible comparison](../../scripts/benchmark_kam_shared_prefix_mirroring.py)


## Copied-cache result on both GPU classes

| GPU | Tokens | Batched Flash p50 | Serial p50 | Forked p50 | Paired median saved vs batched | Forked exact decisions |
|---|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | 4,096 | 416.9 ms | 389.1 ms | 226.5 ms | 45.69% | 93/96 |
| RTX PRO 6000 | 8,192 | 878.8 ms | 892.8 ms | 492.3 ms | 43.98% | 96/96 |
| L4 | 4,096 | 2,572.8 ms | 2,588.2 ms | 1,432.2 ms | 44.39% | 93/96 |
| L4 | 8,192 | 5,616.1 ms | 5,624.9 ms | 3,026.0 ms | 46.12% | 96/96 |

Both devices passed the 8K speed and pooled-choice gate. The 4K discrepancies involved the same unique question across all three repeats on each device. At 8K, the copied cache raised incremental peak allocation from about **1.82 to 2.25 GiB** on both devices. The profiler identified Flash for ordinary batch prefill and efficient SDPA for the cached continuation. The first L4 launch hit its time limit before writing a receipt, then both width-specific restarts completed. Source and decision traces are archived separately for the original RTX and restarted L4 runs. [Numeric summary and dispatch traces](../../results/nonlinear_qk_evidence_binding/shared-prefix-summary.json) · [Original receipts](../../results/nonlinear_qk_evidence_binding/shared-prefix-outcomes.json.gz) · [Scheduler record](../../results/nonlinear_qk_evidence_binding/shared-prefix-scheduling.txt)

The follow-up shares the physical prefix instead of copying it and uses two fused partitions for each suffix. [Shared KV implementation and head-to-head results](SHARED_KV_PARTITION.md#matched-hipergator-timings)
