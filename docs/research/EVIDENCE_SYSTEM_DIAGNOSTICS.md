# GPU systems checks for protected attention and nonlinear scoring

## Causality on the BF16 protected reader

On RTX PRO 6000, keep the query, key and value prefixes fixed and either change the suffix or remove it. Check the protected runtime from the evidence-loss experiment and a separately fingerprinted build with causal proxy dispatch. The eight synthetic tests cover prefix lengths 511, 617 and 4,093, a context up to 8,192, and an all-tied proxy panel. For both edits, every audited route slot and BF16 output in the prefix agreed bit for bit. The audit also checks that the active slots are causal, keep the forced blocks and have no repeated block. The first attempt imported the fixed-length kernel when testing the dispatch argument. The retry explicitly loads both kernel versions and records their source hashes. [HPG numerical result](../../results/general_benchmarks_evidence_loss/prefix-routing-hpg.json) · [Exact Lean prefix specification](PrefixRouting.lean)

The route count explains where the savings can come from. With \(b\ge 2\) full 64-token blocks, there are two query tiles per block and four mean-key scores per eligible older block. The exact logical total is \(4(b-2)(b-1)\). The eligible routing pass grows quadratically in sequence length at fixed block size. The subsequent exact read uses at most 512 scores per token. At 8,192 tokens this gives 64,008 logical routing scores and at most 4,194,304 selected scores per head, compared with 33,558,528 dense causal scores. Physical dot work also depends on padding, tensor-core tiling and data movement. [Lean work count](RoutingWork.lean)

## Full-model CUDA attribution and packed FFN

A correlation audit attached 53.31–60.72% of summed CUDA activity to CPU operator scopes on four batch/length shapes and both runtime policies. Feed-forward accounted for 56.4–70.7% of the **attached** activity. Backbone attention accounted for 18.3–29.9%. The remaining 39.28–46.69% of total activity lacked a compatible trace correlation. Treat the matched full-forward synchronization as the latency measurement.

Packing the gate and up projections into one matrix reproduced all 128 audited logits. Across eight shape/runtime conditions, median wall-time change ranged from −0.05% to +0.99%, while incremental peak allocation increased by 23.87–24.01%. The alias-backed weights removed duplicated resident storage, and the packed activation still raised peak allocation. Retain the separate projections for this implementation. [Profile summary](../../results/general_benchmarks_evidence_loss/systems-components-summary.json) · [Trace and timing receipts](../../results/general_benchmarks_evidence_loss/systems-components-outcomes.json.gz)

## Separate SiLU and product versus fused SwiGLU

Keep all three feed-forward weight matrices and both attention policies fixed. Fuse only the BF16 gate SiLU and its product with the up projection, preserving the intermediate BF16 rounding. Require bitwise agreement on every finite BF16 gate input at unit multiplier, three sampled layers on native held-out batches, and all sampled output logits. Benchmark the candidate only if it passes all three fidelity checks. Use synchronized interleaved full-model prefill at batch sizes one and four, both at 4K and 8K. [Matched fusion benchmark](../../scripts/benchmark_kam_fused_swiglu.py)

All four RTX PRO 6000 shapes returned the same fidelity decision. The fused path agreed on 64,772 of 65,280 finite BF16 gate encodings at unit multiplier. The 508 disagreements had a maximum absolute error of \(1.1755\times10^{-38}\). At layers 0, 16 and 31, every sampled native SwiGLU activation agreed, and all 128 audited logits across the shape and attention-policy cells agreed. The exhaustive gate failed. The benchmark omits performance numbers under that predeclared rule. HPG job 53267683 completed all four checks. [Parity summary](../../results/general_benchmarks_evidence_loss/fused-swiglu-summary.json) · [Original parity receipts](../../results/general_benchmarks_evidence_loss/fused-swiglu-outcomes.json.gz)



### Why the original fusion failed the gate

The isolated GPU activation repeated the same 508 failures before the product. Every disagreement arose in the two lowest gate magnitude exponent classes and produced a signed zero in the candidate. For example, the positive gate encoding `0x0002` produced native activation `0x0001` and candidate `0x0000`. Across nine finite scales, the candidate fused output agreed bit for bit with an ordinary product fed the candidate's isolated activation. The mismatch is therefore localized to the rounded activation in this diagnostic. [Original bit-pattern probe](../../results/general_benchmarks_evidence_loss/fused-swiglu-rounding.json) · [Probe implementation](../../scripts/probe_kam_fused_swiglu_rounding.py)

### Corrected small-magnitude branch

The follow-up directly rounds half of the raw magnitude for the two affected exponent classes and retains the input sign. Lean proves the integer operation rounds to the nearest magnitude with ties to even, and bounds the output by the smallest normal endpoint. The GPU gate now checks every finite BF16 gate encoding against nine fixed multipliers before measuring full-model latency. It also repeats the natural activation and output-logit comparisons. [Integer rounding proof](TinyRounding.lean) · [Corrected benchmark](../../scripts/benchmark_kam_fused_swiglu.py)

The corrected path reproduced all 587,520 finite-gate and fixed-multiplier cases per shape and every sampled activation at layers 0, 16 and 31. All 128 audited output logits matched across shape and attention-policy cells. This passed the expanded gate and enabled the synchronized full-model comparison with the separately rounded PyTorch reference.

| Batch and width | Flash p50, separate → fused | Protected p50, separate → fused | Incremental peak allocation growth |
| --- | ---: | ---: | ---: |
| 1 × 4K | 197.30 → 192.77 ms | 188.75 → 184.13 ms | +6.82% |
| 4 × 4K | 836.04 → 818.00 ms | 807.60 → 790.71 ms | +6.85% |
| 1 × 8K | 448.25 → 438.91 ms | 406.10 → 397.76 ms | +6.84% |
| 4 × 8K | 1,776.99 → 1,741.39 ms | 1,620.36 → 1,588.32 ms | +6.86% |

Median prefill decreased 1.98–2.45% and p95 decreased 1.91–2.29%. The extra output buffer is a candidate source of the allocation increase. An independent trial will test overwriting the ephemeral gate tensor under the same parity contract. HPG jobs 53267683, 53274861 and 53270971 completed the corrected comparisons. [Expanded audit and timing summary](../../results/general_benchmarks_evidence_loss/fused-swiglu-corrected-summary.json) · [Original receipts](../../results/general_benchmarks_evidence_loss/fused-swiglu-corrected-outcomes.json.gz)

### Reusing the gate buffer

Reuse the inference-only gate output as the product buffer after the up projection has allocated disjoint storage. Each contiguous lane reads its original gate and up values and overwrites its own gate value once. Lean proves this pointwise equality under disjoint inputs and a complete unique schedule, and verifies the address map for valid uniform tile lanes. The GPU checks separately cover BF16 arithmetic and the downstream model. [Pointwise reuse proof](PointwiseReuse.lean)

The three-way interleaved HPG retest compared separate PyTorch, corrected fusion with a new output, and corrected fusion reusing the gate. Both fused versions passed all 587,520 activation-input cases per shape and reproduced all sampled natural activations and 128 output logits. Reuse improved median full-model prefill by 1.92–2.55% and p95 by 1.81–2.30% versus the separate path, while reducing incremental peak allocation by 17.05–17.15% across the eight cells.

| Batch and width | Flash median, separate → reuse | Protected median, separate → reuse | Incremental peak, separate → allocating → reuse |
| --- | ---: | ---: | ---: |
| 1 × 4K | 195.86 → 191.21 ms | 187.62 → 182.85 ms | 0.458 → 0.489 → 0.380 GiB |
| 4 × 4K | 837.36 → 820.46 ms | 809.45 → 792.12 ms | 1.823 → 1.948 → 1.511 GiB |
| 1 × 8K | 453.75 → 445.03 ms | 410.77 → 402.20 ms | 0.913 → 0.976 → 0.757 GiB |
| 4 × 8K | 1,762.47 → 1,728.65 ms | 1,606.79 → 1,571.78 ms | 3.644 → 3.894 → 3.019 GiB |

Peak allocation is the incremental PyTorch allocation above the loaded benchmark baseline. Model weights, client queues and tokenization are outside this difference. Only the inference benchmark uses the in-place patch. GPU jobs 53273975, 53273974 and 53273758 completed the comparisons. [Matched sample results](../../results/general_benchmarks_evidence_loss/fused-swiglu-reuse-summary.json) · [Original receipts](../../results/general_benchmarks_evidence_loss/fused-swiglu-reuse-outcomes.json.gz)

## When exact SiLU expressivity survives finite precision

Lean proves that four bias-free SiLU units compute the sign of the interaction of two real cues. The measured numerical check covers 3,300 signed pairs of power-of-two magnitudes on CPU and on RTX PRO 6000.

| Four-unit witness | CPU correct / ties / wrong | RTX PRO 6000 correct / ties / wrong |
| --- | --- | --- |
| BF16 throughout | 816 / 2,480 / 4 | 816 / 2,480 / 4 |
| Float32 throughout | 2,844 / 424 / 32 | 2,852 / 420 / 28 |
| Float64 throughout | 3,300 / 0 / 0 | 3,300 / 0 / 0 |

Widening only the final sum preserved the original failure counts. Widening the preactivations, SiLU and final sum from BF16 to float32 raised the GPU correct count to 2,852. The explicit product gave the correct sign on every case in all three tested dtypes. This isolates a precision limit for the exact four-SiLU construction on these coordinates. Natural encoders and learned parameters can have different score scales and require their own audit. [CPU grid](../../results/general_benchmarks_evidence_loss/silu-precision-cpu.json) · [GPU grid](../../results/general_benchmarks_evidence_loss/silu-precision-hpg.json) · [Exact SiLU proof](SiLUBinding.lean)

HPG jobs 53255695, 53255696 and 53257752 produced the four detailed traces and packed comparisons. The precision test ran on 53255695. The successful protected prefix retry ran on 53259141. [Profiling code](../../scripts/profile_kam_prefill_unassigned.py) · [Precision replay](../../scripts/probe_kam_silu_precision.py)
