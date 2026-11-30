# Full-width prefill and cached response fidelity

The fixed-layout QASPER replay bounds native-only early exits at 4.23% of synchronous rounds. A cache can address the repeated forward work directly. The earlier integrated cache missed its token-decision gate, with differences already visible in layer-zero projections when the initial physical width changed. This pilot keeps the initial prefill shape and attention plan identical to the existing answer reader, then switches to cached row-by-row decoding. [QASPER work bound](QASPER_EVIDENCE_SUFFICIENCY.md#how-much-batch-work-can-early-abstention-save) · [Prior projection attribution](DECODE_LAYER_ATTRIBUTION.md)

Freeze eight distinct articles and eight supported/unanswerable pairs selected by hash from the controlled SQuAD depth fixture. Assign four pairs to each target position. Use identical four-request batches at 4K and 8K with the first frozen answer checkpoint. Compare incremental execution against repeated full-width prefill separately for 32-query Flash and full Flash. The first forward uses the full padded input and the original fixed boundary between protected and dense query rows. Capture every backbone key/value layer and the same four live-adapter key/value histories. In each subsequent step, overwrite the current position before reading just the causal prefix. Both readers use dense backbone attention for these response queries. The exact model's causal stack preserves states strictly earlier than each overwrite. Floating-point agreement remains an empirical gate. [Frozen audit slice](../../results/general_benchmarks_evidence_loss/squad-window-cache-manifest.json) · [Causality and fixed-tail proof](ResponseTailWindow.lean) · [Audit code](../../scripts/diagnose_kam_window_cache.py)

Use the uncached reader's greedy tokens as the common response history through EOS or 24 tokens. Require bitwise first-decision logits, at least 99% matching top-one choices at active positions, and no disagreement when the reference top-one lead is at least 0.25 logits. Require the gate for both readers at each width before extending to separately frozen QASPER responses. Run this as a numerical pilot and report cache storage and vocabulary fidelity. A later speed comparison requires the independent output check and separate whole-request timings.

## HiPerGator pilot

Full-width capture preserved the first-decision logits bitwise across both readers and widths. The two 32-query paths matched every audited top-one decision. The 8K full-Flash path changed one low-margin decision and missed the 99% gate. The common gate therefore did not clear all four conditions. [Pilot metrics and footprints](../../results/general_benchmarks_evidence_loss/squad-window-cache-summary.json) · [Two verified GPU receipts](../../results/general_benchmarks_evidence_loss/squad-window-cache-outcomes.json.gz) · [Slurm submissions](../../results/general_benchmarks_evidence_loss/squad-window-cache-scheduling.json)

| Width | 32-query Flash matches | Full Flash matches | Confident disagreements | Backbone cache per B4 |
| ---: | ---: | ---: | ---: | ---: |
| 4K | 64 / 64 | 57 / 57 | 0 | 2 GiB |
| 8K | 68 / 68 | 71 / 72 | 0 | 4 GiB |

The four live-token adapters added 16 MiB at 4K and 32 MiB at 8K. The largest observed vocabulary-logit changes were 0.375 at 4K and 0.281 at 8K across readers. The remaining 8K Flash disagreement occurred after an exact first decision, so it localizes to incremental execution on this panel. The successful 32-query cases motivate a separate within-reader test on unseen prompt groups with actual greedy output feedback and synchronized latency.

## Closed-loop 32-query replication

Freeze 24 SQuAD articles that were outside the teacher-forced cache pilot. Use the original depth fixture to hold physical width exactly at 4K or 8K and put 12 selected target pairs at each position. Both paths use the 32-query reader and generate from their own output through EOS or 24 tokens. Compare all 144 response presentations per width across three frozen checkpoints. Warm every incremental token shape, rotate the measurement order, and include full-width cache construction in first-decision and generation time. Report peak allocated memory and resident cache storage. [Frozen prompt groups](../../results/general_benchmarks_evidence_loss/squad-window-cache-closed-loop-manifest.json) · [Closed-loop runner](../../scripts/eval_kam_window_cache_closed_loop.py)

A passing width needs bitwise first-decision logits on every batch, identical complete output tokens and lengths on every presentation, and at least 25% lower paired median generation time. Report the two widths separately. Resample the four-request batches while keeping the checkpoint outcomes for each batch together. This tests the fixed-width 32-query reader's implementation fidelity and timing.

## Exact logical lengths for ragged caching

For a prompt of length \(L\), use the same full-width prefill boundary \(L+C-W\) where \(C\) is the decode cap and \(W\) is the dense window. The query used to emit token \(s\) is at \(L+s-1\). Lean verifies that every generated query stays in the dense window whenever \(C+1\le W\). Each row may have its own \(L\). Masking a static cache to valid indices within a row gives exactly the same normalized weighted sum as reading the physically cropped prefix. An independent CPU check reconstructed this support at all 6,336 prompt–response positions in the QASPER train, calibration, and test fixtures. The floating-point kernel and closed-loop reader comparisons remain necessary to quantify numerical fidelity. [Exact prefix and window proofs](ResponseTailWindow.lean)

## Avoiding repeated ragged KV copies

The gathered-prefix implementation creates a contiguous key and value buffer for each layer and decode step. For $L$ total valid tokens across the batch, 8 KV heads of dimension 128 and BF16 require $4,096L$ bytes of freshly materialized data per layer, plus the corresponding source reads. PyTorch 2.8's varlen Flash path accepts a physical sequence offset and a separate valid length for each row. If the mask is honored, the same persistent buffer can serve every step without gathering the prefixes. [Pinned PyTorch interface](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/native_functions.yaml#L13450) · [CUDA dispatch](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/transformers/cuda/attention.cu#L1056-L1081)

The component comparison tests for bitwise output agreement with gathered prefixes on four unequal rows at widths 512, 4,096 and 8,192 over four decode positions. Deliberately changing every masked suffix checks row isolation on device. One-layer GPU event timing includes both explicit gathers in the reference. This component check does not include model projection, cache construction, or whole-generation latency. [GPU audit script](../../scripts/diagnose_kam_static_flash_cache.py)

### HPG L4 device results

On NVIDIA L4 with PyTorch 2.8.0+cu128, all twelve comparisons matched bitwise and every masked-suffix perturbation preserved the result. The separate hard top-four Triton kernel matched all 768 output values against independently cropped rows. The varlen Flash prefix read matched independent Torch FP32 arithmetic within 0.001954 absolute error after BF16 rounding. [Static Flash receipt](../../results/general_benchmarks_evidence_loss/static-flash-l4-result.json) · [Hard-read and dense reference receipt](../../results/general_benchmarks_evidence_loss/ragged-window-l4-result.json) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/ragged-cache-l4-sacct.txt)

| Physical width | Gathered prefix | Static buffer | Materialized data avoided per layer |
| ---: | ---: | ---: | ---: |
| 512 | 42.18 µs | 30.91 µs | 6.29 MiB |
| 4,096 | 541.76 µs | 126.45 µs | 48.29 MiB |
| 8,192 | 1,243.78 µs | 426.62 µs | 96.29 MiB |

The single-layer reduction was **76.7% at 4K** and **65.7% at 8K**. First-decision and full-generation comparisons must still account for full-width prefill, cache construction, adapter reads, and projection arithmetic. The RTX PRO 6000 component jobs were submitted separately.

At 8K, removing the two gathers avoids explicitly materializing 3.01 GiB across all 32 layers per decode step, plus accesses to gather the source data. Dividing the gather's idealized read-plus-write bytes by the measured timing difference gives about 244 GB/s at 4K and 247 GB/s at 8K, consistent with the L4's 300 GB/s peak memory bandwidth. These are estimates from buffer sizes and runtimes. Cache hit rates and actual DRAM traffic require hardware counters. [NVIDIA L4 specifications](https://www.nvidia.com/en-us/data-center/l4/)

### Closed-loop native QASPER on L4

Use the 16 shorter cases in the frozen ragged QASPER check, with input prompts up to 4,096 tokens and batch size four. Compare uncached repeated prefill, gathered-prefix caching, and the static buffer on all three frozen checkpoints. Each reader generates from its own feedback to EOS or 24 tokens. Rotate the timing order and include cache capture in first-decision and total generation latencies. Report exact output agreement, publisher F1 and EM, native abstention, peak allocated bytes, and p50/p95 timings. The subset contains one native unanswerable paper, which makes fidelity its primary purpose. Require all 48 outputs and every first-decision logit to match, and a median generation reduction of at least 25% versus the uncached reference, before calling this a validated speedup. The wider RTX PRO 6000 check uses its own committed comparison. [Frozen ragged QASPER cases](../../results/general_benchmarks_evidence_loss/qasper-ragged-cache-manifest.json) · [Closed-loop runner](../../scripts/eval_kam_ragged_window_cache.py)

### L4 generation result

The static and gathered caches matched **48 of 48** complete outputs. Both reproduced the uncached first-decision logits bitwise, and both diverged from one uncached response in the same 4,096-wide batch. The static buffer saved **3.25% [1.40%, 4.13%]** paired median generation time versus the gathered cache. It saved **93.73% [78.96%, 94.58%]** versus uncached generation, with the exact-output gate unmet. [Three checkpoint receipts](../../results/general_benchmarks_evidence_loss/qasper-static-cache-l4-outcomes.json.gz) · [Paired summary](../../results/general_benchmarks_evidence_loss/qasper-static-cache-l4-summary.json) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/qasper-static-cache-l4-sacct.txt)

| 32-query implementation | Supported F1 | First decision p50 | Generation p50 | Peak above loaded model p50 |
| --- | ---: | ---: | ---: | ---: |
| Uncached | 12.21 | 4.77 s | 101.61 s | 1.71 GiB |
| Gathered-prefix cache | 12.46 | 4.77 s | 6.49 s | 3.59 GiB |
| Static ragged cache | 12.46 | 4.78 s | 6.26 s | 3.59 GiB |

Supported EM and native abstention were zero in this 16-paper fidelity panel. The performance comparison isolates a cache implementation on the same reader. Replay the divergent batch with the uncached token history supplied to both caches. Measure per-token vocabulary margins, error range, and whether the two cached logits agree. Use this retrospective batch only to localize the numerical failure and quantify potential low-margin fallback work.

The common-history replay observed **45 active decisions**. Gathered and static vocabulary logits matched bitwise throughout. The one disagreement occurred at the fifth decision. The uncached top-one lead was **0.125 logits** and became an exact cached tie. The vocabulary error range was **0.25** there, so the formal stability condition did not apply. The cache lead was zero on that one active batch step. This diagnostic fixes the original batch and checkpoint. [Token-level trace](../../results/general_benchmarks_evidence_loss/qasper-l4-cache-divergence-trace.json) · [Vocabulary stability theorem](SoftmaxStability.lean)

### One-pass verification of cached proposals

Generate a greedy proposal through the static cache. Evaluate the identical uncached 32-query reader on the completed proposal in one padded forward and check every proposed token, including the first EOS in each row. Read the full vocabulary at the same four-row projection shape as the ordinary decoder. If every active decision matches, return the proposal. On the first batch mismatch, retain the verified prefix, write the corrected target token, and finish with the ordinary reader. This is a greedy speculative-decoding variant with the faster numerical cache as proposer. [Speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html) · [Verifier and rollback](../../scripts/eval_kam_verified_response_cache.py)

The Lean theorem assumes that the verifier depends only on the prefix before each candidate. Under that condition, accepting a prefix gives exactly the ordinary greedy prefix, and the verifier's first corrected token also agrees with ordinary decoding. The exact proof leaves numerical prefix fidelity and actual latency to the hardware comparison. [Verified proposal and corrected token](PrefixRouting.lean)

Use the 16 other frozen QASPER test papers with 1K–4K prompts that fit a complete 24-token response in 4K and were outside the prior cache cases. The selected records are all supported. Benchmark 48 paired responses over the same three checkpoints, with B4, on HPG L4. Require identical first-decision logits and all complete returned token sequences and lengths, with at least 25% faster median full generation. Count the proposal, full verification forward and any correction in latency, and separately report how many batches needed repair. Report the timing of the first internal logits and complete validated responses. [Frozen input commitment](../../results/general_benchmarks_evidence_loss/qasper-verified-cache-manifest.json)

### One-pass verified generation on HiPerGator

The verified cache passed the full-output and speed gates on the L4. All **48 of 48** returned token sequences and lengths matched the uncached reader, and the first-decision logits were bitwise identical in all 12 batches. All 48 cache proposals also matched, and the verifier accepted all 12 batches without repair. This panel establishes exact accepted outputs and leaves GPU suffix repair on the earlier divergent batch untested. [Verified generation summary](../../results/general_benchmarks_evidence_loss/qasper-verified-cache-summary.json) · [Three checkpoint receipts](../../results/general_benchmarks_evidence_loss/qasper-verified-cache-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/verified-cache-wide-probe-sacct.txt)

| 32-query reader | First internal logits p50 / p95 | Complete generation p50 / p95 | Peak above loaded model p50 |
| --- | ---: | ---: | ---: |
| Uncached | 4.15 / 5.21 s | 69.88 / 109.40 s | 1.48 GiB |
| One-pass verified cache | 4.18 / 5.23 s | 9.50 / 11.75 s | 3.11 GiB |

The paired median generation reduction was **85.22% [75.67%, 88.50%]**, including the proposal and full verification forward. The median proposal took **5.26 s**, and the median verification took **4.25 s**. Both arms scored **48.62 F1** and **25.00% EM**. The selected papers were all supported, and each arm abstained on **18.75%** of presentations.

### Original divergent batch and suffix repair

Replay the four questions in the original order and at the recorded prompt lengths on L4, using the same 4,096-wide padded envelope and checkpoint 731211. Require the proposal to reproduce the tracked discrepancy at the fifth decision of the affected response, then require all four repaired sequences and lengths to equal uncached greedy generation and the first-decision logits to be bitwise identical. This is a targeted replay of the earlier failure. [Original divergence trace](../../results/general_benchmarks_evidence_loss/qasper-l4-cache-divergence-trace.json) · [Replay submission](../../slurm/qasper_suffix_repair_l4.sbatch)

The cache reproduced the original mismatch on the third response at its fifth decision. The one-pass verifier kept the accepted prefix, corrected the next token, and completed the suffix. Exact agreement increased from **3 of 4 proposals to 4 of 4 final responses**, including lengths. The first-decision logits matched bitwise. Complete generation took **88.74 s** with verification and repair and **102.87 s** uncached. Repair accounted for **77.01 s**. These timings describe the single batch with a reproduced failure. [Matched replay receipt](../../results/general_benchmarks_evidence_loss/qasper-l4-suffix-repair-result.json)

### RTX PRO 6000 cache fidelity

On the RTX PRO 6000, the static valid-length read matched the gathered reference bitwise on all 12 component comparisons. The 4K and 8K layer timings fell from **50.20 to 32.05 µs** and **171.68 to 51.47 µs**, including the gathers. The separate ragged mask audit passed at 512, 4K, and 8K. [Static buffer receipt](../../results/general_benchmarks_evidence_loss/static-flash-rtx-result.json) · [Ragged mask receipt](../../results/general_benchmarks_evidence_loss/ragged-window-rtx-result.json)

Without an output verifier, the gathered RTX cache matched **94 of 96** complete responses on 32 ragged QASPER papers. First logits matched bitwise. Batch generation p50 fell from **21.68 to 1.43 s**. The fixed-width SQuAD comparison matched **143 of 144** complete responses at each of 4K and 8K, with bitwise first logits throughout. All three integrated comparisons missed the exact-output criterion. [Ragged QASPER scores](../../results/general_benchmarks_evidence_loss/qasper-ragged-cache-rtx-summary.json) · [Fixed-width SQuAD scores](../../results/general_benchmarks_evidence_loss/squad-closedloop-cache-summary.json)

### Cached retry after a rejected proposal

Capture the ordinary reader's KV buffers on the first verification pass. If verification rejects a token, keep the accepted prefix, write the verified correction, and generate another proposal from the resulting prefix using the captured cache. Verify that proposal in a second ordinary pass. If it still differs, finish its remaining suffix with ordinary decoding. The HPG L4 pilot tests whether the original mismatch reproduces and whether the second proposal avoids uncached repair while preserving every output. [Exact prefix correction](PrefixRouting.lean) · [Pilot submission](../../slurm/qasper_suffix_retry_l4.sbatch)

The L4 retry reproduced the fifth-token rejection. The second proposal passed verification and all four outputs matched exactly, including lengths and first logits. Full generation took **18.18 s** with cached retry, **88.91 s** with uncached suffix repair, and **103.14 s** uncached. The retry proposed the new suffix in **1.10 s** and verified it in **5.25 s**. These are timings on one deliberately selected divergent batch. [Paired retry receipt](../../results/general_benchmarks_evidence_loss/qasper-l4-suffix-retry-result.json)

The RTX extension uses all 64 other frozen QASPER papers with 4K–8K prompts, outside both earlier cache panels. Rotate uncached, verified with ordinary suffix repair, and verified with one cached retry across four-request batches and all three frozen checkpoints. Require exact output tokens and lengths for all 192 presentations, bitwise first logits, and at least 25% median paired completion time savings. Include verification, repair, and peak GPU allocations. [Frozen 64-paper manifest](../../results/general_benchmarks_evidence_loss/qasper-verified-cache-long-manifest.json)

### Exact 4K–8K generation on 64 QASPER papers

Both verification policies reproduced **all 192 complete uncached responses** and all first-decision logits on RTX PRO 6000. The raw proposal matched 187 responses. Five of 48 batches had a rejected proposal, and the second proposal passed verification in all five. The median paired time saving versus uncached generation was **90.19% [89.85%, 90.41%]** for cached retry. [Paired results](../../results/general_benchmarks_evidence_loss/qasper-verified-cache-long-summary.json) · [Original GPU receipts](../../results/general_benchmarks_evidence_loss/qasper-verified-cache-long-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/blind-and-cache-hpg-accounting.txt) · [Source pinned to the GPU run](https://github.com/Jibby2k1/KAM/blob/80762ccdb91612d66a5b7c0727cb9ea8199035e9/scripts/eval_kam_verified_response_cache.py)

| Serving path for the 32-query reader | Exact outputs | Generation p50 / p95 | Peak above loaded model p50 / p95 |
| --- | ---: | ---: | ---: |
| Uncached reference | 192/192 | 29.41 / 39.55 s | 3.07 / 3.63 GiB |
| Verification and ordinary suffix repair | 192/192 | 3.28 / 20.52 s | 6.46 / 7.65 GiB |
| Verification and one cached retry | 192/192 | **3.29 / 4.86 s** | 6.46 / 7.65 GiB |

The accepted-batch verifier medians were nearly identical across the two repair policies. On rejected batches, uncached suffix repair took **11.22–35.10 seconds** total and cached retry took **3.81–5.71 seconds**. Capturing a cache changes peak memory relative to the uncached reference. All three arms had the same scores on this length-selected fidelity panel, **26.31 F1** and **8.77% EM** on supported questions, plus **80.95% exact abstention** on seven native-null papers evaluated across three checkpoints. The generation speed comparison uses the same reader with repeated uncached model execution as its reference. A separate head-to-head experiment measures full Flash with ordinary KV caching.

### Where the numerical paths first diverge

Replay the earlier L4 rejection, the two earliest rejected RTX batches, and one accepted RTX batch selected by width and checkpoint. Use the uncached token prefix through the affected decision. Record the backbone layer inputs, projections, attention reduction outputs, feed-forward linear stages and normalized final states. Compare the ordinary cache with a cache refreshed from the true prefix and then with the same refreshed cache while forcing each layer's true input. This separates a history effect from differences that remain with the current input and prior cached states controlled.

In all four batches, the first recorded difference was the layer-zero **key projection**. Layer-zero query projections matched all 16 rows bitwise. The largest layer-zero key change was **0.0625**, and value and attention outputs also differed downstream. The uncached vocabulary leads at the three different decisions were **0.125** on L4 and **0.000** and **0.125** on RTX. The accepted RTX batch still had key projection differences, with every uncached lead at least **2.5625**. Refreshing the prefix cache restored the disputed L4 decision. The two RTX disagreements persisted when the cache was refreshed and each layer received its true input. The RTX differences both occurred on the first incremental step. These targeted batches locate the earliest measured rounding change and show that refreshing the history alone cannot restore both RTX decisions. [Manifest](../../results/general_benchmarks_evidence_loss/qasper-cache-drift-manifest.json) · [Paired summary](../../results/general_benchmarks_evidence_loss/qasper-cache-drift-summary.json) · [Stage-level receipts](../../results/general_benchmarks_evidence_loss/qasper-cache-drift-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/native-layout-drift-hpg-accounting.txt)

### Matching projection and attention shapes

In one batch per GPU, pad selected current-row inputs into the original linear projections and compare their outputs with simultaneous full prefill. The component audit covers 35 projections across five backbone layers. On **L4**, four physical projection rows per request gave bitwise agreement in all **35/35**, compared with **25/35** with one row. On **RTX PRO 6000**, four rows matched **25/35**. The first tested shape that matched all 35 was 1,024 rows. The key and value projections both first matched with 512 rows on RTX. Shape-dependent arithmetic was nonmonotonic in the padding size. [Projection and model outputs](../../results/general_benchmarks_evidence_loss/qasper-cache-shape-summary.json) · [Original receipts](../../results/general_benchmarks_evidence_loss/qasper-cache-shape-outcomes.json.gz)

Test the compact four-row shape in full generation on the four known batches. Compare padding backbone key and value projections, padding all backbone and adapter linear projections in the cache path, and also matching the prefill's packed 32-query attention layout with dummy rows. Each arm returns the selected real query row and preserves the initial prefill. They were timed without the exact-output verifier to isolate the effect of shape. [GPU projection sweep](../../scripts/benchmark_kam_cached_projection_shape.py) · [Closed-loop replay](../../scripts/eval_kam_shape_matched_cache.py) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/question-and-shape-hpg-accounting.txt)

| Cache path | Matching outputs across 16 requests | Rejected batches repaired |
| --- | ---: | ---: |
| Ordinary static KV | 13/16 | 0/3 |
| Four-row backbone key and value projections | 13/16 | 0/3 |
| Four-row backbone and adapter projections | 13/16 | 0/3 |
| Four-row projections and packed 32-query Flash | 14/16 | 1/3 |

The successful RTX replay took **1.60 s**, compared with **1.37 s** for the static cache. The L4 mismatch persisted despite bitwise agreement in the separate 35-module probe. First logits were bitwise equal in all replayed arms. These selected failure cases establish that compact projection padding alone is insufficient for the end-to-end exactness gate. Keep cached retry with exact verification as the fidelity reference.

### Vocabulary readout precision at near ties

Using the same uncached token histories, compute the vocabulary scores from both hidden states in FP32 with TF32 disabled. On these four targeted batches, the ordinary BF16 readout agreed across the two paths on **11/14** active decisions. FP32 agreed on **13/14**. Recomputing only when the BF16 lead was at most 0.25 gave the same 13 agreements. The BF16 top eight contained the FP32 winner on all 28 active reader–decision combinations. The remaining RTX difference had FP32 leads of approximately **0.013** for the uncached state and **0.007** for the cached state, still favoring different tokens. Changing readout precision defines a different decoder policy, and it missed exact agreement even under this shared policy. [Targeted comparison](../../results/general_benchmarks_evidence_loss/qasper-cache-readout-precision-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/qasper-cache-readout-precision-outcomes.json.gz)
