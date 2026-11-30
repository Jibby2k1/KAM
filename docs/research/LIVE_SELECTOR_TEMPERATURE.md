# Can fused soft attention recover the top-four checkpoint's advantage?

On complete WikiText, taking the trained top-four adapter back to ordinary soft attention increased perplexity by 2.14%. Keep its step-256 weights fixed in all three seeds. Change only the read in its four live residual adapters. The frozen Llama backbone always uses full Flash. The experiment tests whether increasing the fused soft weights' concentration can recover part of the fixed checkpoint's advantage, with measured cost against the explicit top-four path. [Frozen selector crossover](LIVE_SELECTOR_TRAIN_INFERENCE.md)

For fixed scores and a top-four boundary gap \(g=s_{(4)}-s_{(5)}\), the Lean-verified inequality bounds the change in discarded-to-retained odds when inverse temperature increases from \(1\) to \(\beta\). The multiplier is at most \(\exp[-(\beta-1)g]\). The causal top-four set does not change under positive score scaling for the same row. Sharpening also changes the relative weights within that set. It may change later-layer queries and keys, and it does not guarantee any perplexity or retrieval improvement. [Formal tail-odds inequality](SoftmaxStability.lean)

Run the numerical pilot at 4,096 and 8,192 on two locked validation windows. Compare fused soft at inverse temperature one with the explicit FP32-score soft definition. Require mean absolute token NLL error at most 0.01, absolute signed mean at most 0.001 and maximum at most 0.15 in both shapes. Verify the fixed-row log-odds inequality to 0.0001 on sampled query positions in each layer. The test uses a frozen BF16 Flash implementation and records observed errors rather than asserting floating-point identity.

On 45 official PG-19 validation books, evaluate inverse temperatures **1, 2, 4, 8 and 16** plus the unchanged explicit top-four reference. Select a single fused temperature across all three seeds by mean token NLL, breaking ties in favor of smaller inverse temperature. Seal the selection before using the book-disjoint 86-book test panel. Score the same 147,968 held-out target tokens at 8K for selected fused soft, fused soft at one, and explicit top-four. The books and evaluation windows match the longer-training comparison, which uses its own checkpoint and separate rule. Rotate run order under equal batch geometry and measure prefill CUDA event latency, tail latency and extra peak GPU memory inclusive of the loss readout. This latency excludes warmup, tokenization and host overhead. [Locked book panels](LIVE_SELECTOR_TRAINING_SCALE.md)

Advance only when the test gap between unit-temperature soft and explicit top-four exceeds 0.002 nats per token, the selected temperature recovers at least half of that NLL gap with a positive paired gain over unit temperature, its perplexity upper bound stays within 1% of top four, and paired median prefill saves at least 5%. Treat the observed gain as language-model serving evidence for the fixed weights. Run a separate evidence-retrieval check if the practical gate holds. [Matched calibration and HPG timing runner](../../scripts/eval_kam_live_temperature.py)

## The BF16 kernel missed the numerical gate

The first pilot on RTX PRO 6000 recorded mean absolute token NLL differences of **0.02049** at 4K and **0.02027** at 8K, above the 0.01 limit. The 4K maximum reached **0.21156** and the 8K signed mean was **−0.00150**. Sampled rows passed the separate odds check. No validation temperature or held-out outcome was computed. [Original BF16 receipt](../../results/general_benchmarks_evidence_loss/live-temperature-bf16-pilot.json)

Try the same pilot in a new run with only the four adapters' fused attention operands cast from BF16 to FP16. Before the output projection, return the fused read to the original BF16 dtype. FP16 can represent BF16 values exactly in the overlapping normal range and has higher significand precision there. Its narrower exponent range can lose information. Check the actual Q/K/V cast against its original and require finite error at most \(2^{-25}\), the half-step in the FP16 subnormal range. Preserve all earlier numerical thresholds and the same validation rule. A passed test applies only to the exact measured execution and does not assert bitwise interchangeability. If the repaired pilot fails, leave the held-out test sealed.

## The FP16 repair also missed the gate

| Fused operands | Context | Mean absolute token NLL change | Signed mean change | Maximum absolute change |
|---|---:|---:|---:|---:|
| BF16 | 4,096 | 0.02049 | +0.00024 | 0.21156 |
| BF16 | 8,192 | 0.02027 | −0.00150 | 0.14397 |
| FP16 | 4,096 | 0.02121 | −0.00074 | 0.16812 |
| FP16 | 8,192 | 0.02090 | −0.00005 | 0.16571 |

FP16 moved both signed means inside the limit. Its largest measured input cast error was **\(2^{-25}\)** at both widths, and the sampled fixed-row odds checks held. Mean absolute token differences still exceeded **0.01**, and both FP16 maxima exceeded **0.15**. The two pilots stopped at the numerical gate. Temperature selection, held-out perplexity, and latency remain unmeasured for this approach. [Original FP16 receipt](../../results/general_benchmarks_evidence_loss/live-temperature-fp16-pilot.json) · [Complete HPG accounting](../../results/general_benchmarks_evidence_loss/live-temperature-pilot-scheduling.txt)
