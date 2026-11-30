# Evidence sufficiency and long-context transfer

The separate joint readout failed the fresh QASPER evidence-sensitivity check and selected no additional abstentions. Pair-only learning improved response to evidence removal. The reader's existing first-token margin remains the reference for testing answerability generalization. [Fresh QASPER results](../../docs/research/QASPER_EVIDENCE_SUFFICIENCY.md#fresh-test-results-on-hipergator)

## Fresh QASPER papers

Train, calibration, and test had 96, 56, and 112 papers, respectively. The test included 16 native-null papers and 44 same-length evidence-removal and sham pairs. All three frozen Llama checkpoints ran on the same RTX PRO 6000 setup with four requests per batch. The cutoff was locked on HiPerGator before the test input was staged. [Protocol and release](../../docs/research/QASPER_EVIDENCE_SUFFICIENCY.md#locked-calibration-result)

| Reader | Supported F1 | Native abstention | First-decision p50 | Whole-generation p50 |
| --- | ---: | ---: | ---: | ---: |
| Protected | 13.73 | 56.25% | 1,175 ms | 24.04 s |
| 32-query Flash | 28.86 | 68.75% | 1,184 ms | 22.99 s |
| 32-query Flash with joint probe | 28.86 | 68.75% | 1,182 ms | 22.99 s |
| Full Flash | 30.28 | 64.58% | 1,258 ms | 24.39 s |

The joint score ranked removal above sham in 51.52% of paired outcomes, compared with 70.08% for the existing margin. Pair-only supervision reached 67.42%, a gain of 15.91 points [6.82, 25.76] over joint training. The locked margin–probe blend recovered 8.33 native abstention points at a 1.60-point supported F1 cost. The gains came from three independent papers, and the blend missed both confidence guardrails. Fifteen of the 16 native papers were clipped, leaving full-paper native recovery thinly measured. [Paired-only results and uncertainty](../../docs/research/QASPER_EVIDENCE_SUFFICIENCY.md#paired-only-test-readout)

Development analysis found that the native-only head reached 0.989 training AUC on its six native papers and 0.369 on disjoint calibration. Pair-only fitting reached 0.736 on the same calibration. At equal weighting, native and pair gradient cosine was −0.497. The fitted objective was numerically well optimized, and the training labels pushed the shared score in competing directions. [Objective path and Lean perturbation bound](../../docs/research/QASPER_EVIDENCE_SUFFICIENCY.md#why-did-the-joint-objective-transfer-poorly)

A controlled readout-width ablation raised pair-only calibration evidence direction from **62.50%** at 32 projected coordinates to **79.17%** with the full hidden state. The paired gain was **16.67 points [4.17, 31.25]** on 16 disjoint calibration pairs. The full-width readout exports to the same size affine vector as the folded 32-coordinate probe. Its weights are locked for a fresh confirmation. [Projection width and fixed export](../../docs/research/QASPER_EVIDENCE_SUFFICIENCY.md#projection-width-diagnostic)

Lean verifies that the stationary ridge head is confined to the span of its training features. The measured span had rank **186** and contained **25.63%** of a median held-out difference's squared norm. A span-only refit reproduced all 48 calibration directions. [Readout geometry and exact proof](../../docs/research/QASPER_EVIDENCE_SUFFICIENCY.md#what-the-full-width-probe-can-learn)

At fixed training-presentation count, using more papers improved direction by **4.90 points [2.19, 7.55]** at budget 24 and **3.59 [0.63, 6.56]** at budget 48. Checkpoint edits on the same paper had median cosine **0.670**. The median was **0.016** across different papers. [Matched training allocation](../../docs/research/QASPER_EVIDENCE_SUFFICIENCY.md#distinct-training-papers-versus-repeated-checkpoint-presentations)

## Position and efficiency

The same-paragraph, exact-length SQuAD control gave 89.79% article-weighted answerability ordering for the original margin and 75.65% for the pair-only probe. In the 8K relocation experiment, moving the same evidence toward the question gained 12.34 points for the 32-query window and 10.87 for full Flash. The 32-query reader reduced median first-decision latency 9.6–9.8% across those positions. The placement effect was visible under both readers. [SQuAD score transfer](../../docs/research/SQUAD_LENGTH_MATCHED_TRANSFER.md#hipergator-results) · [Matched relocation](../../docs/research/SQUAD_CONTEXT_DEPTH.md#hipergator-results)

Folding the projection and probe into one affine readout cut isolated GPU scoring from 38.83 to 8.56 microseconds for four requests. Whole-reader probe overhead was 0.034% in the paired first-decision replay. An oracle that immediately abstained on all native-null rows could save only 4.23% of synchronous decode rounds at the existing batch layout. Repeated model work is a larger end-to-end cost than the score. [GPU readout timing and batch replay](../../docs/research/QASPER_EVIDENCE_SUFFICIENCY.md#projection-folding-microbenchmark)

Keeping the initial full-width prefill preserved first-decision logits exactly in the cache pilot. The 32-query reader matched **132 of 132** active choices under teacher forcing at 4K and 8K. Full Flash missed one low-margin choice at 8K, leaving the common four-condition fidelity gate unmet. [Cache memory and fidelity](../../docs/research/RESPONSE_WINDOW_CACHE_FIDELITY.md#hipergator-pilot)

On an HPG L4, supplying separate valid lengths to a persistent KV buffer eliminated the two prefix gathers and matched all 12 tested Flash outputs bitwise. The component took **126 rather than 542 µs at 4K** and **427 rather than 1,244 µs at 8K**. [GPU component timings and exact logical proof](../../docs/research/RESPONSE_WINDOW_CACHE_FIDELITY.md#hpg-l4-device-results)

In whole-model QASPER generation, the static and gathered L4 caches matched **all 48** outputs, with **3.25% [1.40%, 4.13%]** less paired generation time for the static cache. Both cached paths matched **47 of 48** uncached outputs and every first-decision logit. The static reader cut median generation from **101.61 to 6.26 seconds** compared with uncached execution, and missed the prespecified exact-output gate. [Whole-model quality, memory, and timing](../../docs/research/RESPONSE_WINDOW_CACHE_FIDELITY.md#l4-generation-result)

On a separate 16-paper QASPER panel, one-pass verification matched **all 48** uncached responses and every first-decision logit. Batch generation p50 fell from **69.88 to 9.50 seconds**, with an **85.22% [75.67%, 88.50%]** paired median reduction. The cache proposals already matched on this panel, and the verifier accepted all 12 batches without repair. [Verified outputs, timing, and memory](../../docs/research/RESPONSE_WINDOW_CACHE_FIDELITY.md#one-pass-verified-generation-on-hipergator)

On the original divergent four-question batch, the verifier caught the fifth-token mismatch and restored exact agreement for **all four** final outputs. This repair-inclusive batch took **88.74 s** versus **102.87 s** uncached. [Exact targeted replay](../../docs/research/RESPONSE_WINDOW_CACHE_FIDELITY.md#original-divergent-batch-and-suffix-repair)

A matched cached-retry run repaired that same batch in **18.18 s**, compared with **88.91 s** with ordinary suffix repair and **103.14 s** uncached. The second verification accepted all four outputs. The 64-paper, 4K–8K RTX PRO 6000 comparison then matched all **192** responses and first-decision logits and repaired five rejected batches with zero uncached fallbacks. Cached retry reduced p95 completion time to **4.86 s** from **20.52 s** with ordinary suffix repair. Both cache paths allocated about **6.46 GiB** above the loaded model at the median. [Wide GPU confirmation](../../docs/research/RESPONSE_WINDOW_CACHE_FIDELITY.md#exact-4k8k-generation-on-64-qasper-papers) [Cached retry](../../docs/research/RESPONSE_WINDOW_CACHE_FIDELITY.md#cached-retry-after-a-rejected-proposal)

Against a conventional static KV baseline on 48 Natural Questions pairs, the verified hybrid was **80.86% slower** by the paired median. Against full Flash using the identical verifier, its paired savings were **2.82% [1.24%, 4.75%]**. Both verified readers matched **288/288** outputs against their own references. [Same serving stack, two attention policies](../../docs/research/NQ_CACHED_FLASH_COMPARISON.md#hipergator-results)

## Natural full-context answerability

The new Natural Questions experiment uses 72 calibration and 96 test pairs with distinct articles, unanimous native-null labels, and full 2K–8K contexts matched within 32 tokens. The HPG cutoff lock exactly matched the independent workstation replay. The joint score selected two extra native outcomes on calibration with zero supported F1 loss. The original margin, paired-only score, and blend each chose no override under the same caps. On the held-out inputs a calibration-only lexical model ranked the native label at 61.46% [52.08%, 70.83%], compared with 50% from raw length. [Locked controls and experiment](../../docs/research/NQ_FULL_CONTEXT_ANSWERABILITY.md)

On the 96 held-out pairs, the original margin reached **85.24% [79.34%, 90.62%]** correct ordering, with **71.88%** for the joint probe, **67.71%** for paired-only, and **85.76%** for the blend. The ordinary reader reached **64.25 F1**, **49.65% EM**, and **68.40%** native abstention. In-domain calibration recovered one of 288 native outcomes at zero measured F1 loss. The unchanged QASPER blend cutoff gained 3.82 abstention points at a 1.74-point F1 cost. [HiPerGator test and paired intervals](../../docs/research/NQ_FULL_CONTEXT_ANSWERABILITY.md#full-context-hipergator-test-results)

In the matched witness-removal diagnostic, full Flash raised the paired-only probe's direction from **54.17%** to **69.44%** on the same 24 articles. The exploratory paired gain was **15.28 points [4.17, 27.78]**. This points to information lost earlier in the attention stack as a limit on some frozen scores. [Matched witness responses](../../docs/research/NQ_FULL_CONTEXT_ANSWERABILITY.md#paired-removal-of-annotated-witnesses)

On 56 new Natural Questions articles, the locked full-width QASPER score passed all three evidence-edit criteria with 32-query Flash. It reached **82.14%** on the RTX PRO 6000 and **79.17%** on the L4, gaining **22.62** and **19.05** points over the 32-coordinate probe. This confirms transfer to controlled evidence edits. The test did not measure native abstention or generated answer F1. [Both devices and full-Flash results](../../docs/research/NQ_WIDE_PROBE_CONFIRMATION.md#hipergator-transfer-results)

The same Natural Questions prompts ranked at **68.75%** with an empty article. Fixed subtraction of that question-only margin lost **8.51 points [3.65, 13.72]** relative to the full-article margin, with an additional first-decision pass measuring **58.4 ms** p50 for four requests. [Question-only control](../../docs/research/NQ_FULL_CONTEXT_ANSWERABILITY.md#do-the-questions-alone-reveal-answerability)

The question-only BM25 locator's 512-token windows contained an accepted answer string on **33 of 48** development articles and the full annotated witness on **19**. Median workstation ranking took **1.5 ms**. On 48 independent articles, its blind move improved F1 by **6.66 points [1.16, 12.66]** over original-layout tail 32, at **6.45 s** p50 versus **6.40 s** for four requests. The comparison with the uniform move ranged from **−0.53 to 11.24 points**. [Localization and locked generation protocol](../../docs/research/NQ_LEXICAL_LOCALIZATION.md)

On the 64-pair native replication, the same move lost **1.20 supported F1 points [−7.97, 5.90]** and **0.52 native abstention points [−6.77, 5.73]**. Weighting length bands equally still gave a **−8.85-point** between-cohort difference versus the original layout. [Replication and controlled comparison](../../docs/research/NQ_LEXICAL_LOCALIZATION.md#replication-with-native-unanswerable-questions)

On the 384-paper QASPER cross-domain transfer, the unchanged BM25 move cost **8.03 supported F1 points [5.96, 10.20]**, increased native abstention by **7.03 points**, and increased supported false abstention by **15.99 points**. The uniform move lost **6.19 F1 points**. All **384** independently audited outputs matched uncached execution for their corresponding policy. [Cross-domain results and error decomposition](../../docs/research/QASPER_BLIND_LAYOUT_TRANSFER.md#hipergator-results)

On the separate original-order cohort, adding dense attention at the gold witness rows scored **62.98 F1** against **63.91** for the same causal dot budget on answer-free rows. The 96-query tail reached **70.01 F1** versus **64.83** with 32 queries. Its paired interval ranged from **−0.66 to 12.71 points**. [Equal-work and tail comparisons](../../docs/research/NQ_POSITION_ANCHORS.md#hipergator-result)

After reserving all 488 earlier or frozen Natural Questions articles, exact matching found **162** sign-balanced pairs at 2K–8K within 32 tokens and **300** when including shorter full articles. The resulting disjoint 100/96 calibration/test panels have 392 distinct article identities and balanced signs within all bands. [Corpus capacity, matching proof, and committed panels](../../docs/research/NQ_NATIVE_CAPACITY.md)

On those native test pairs, the locked full-width cutoff recovered one of 288 native outcomes. Correct native abstention moved from **63.89% to 64.24%**, and supported F1 moved from **68.55 to 67.85**. The cutoff met the supported F1 guardrail and missed the native recovery gates. [Frozen native test](../../docs/research/NQ_NATIVE_CAPACITY.md#frozen-native-test-results)

The hindsight shared-threshold sweep for the wider probe needs **4.17 F1 points** for five native abstention points. The best gain within two F1 points is **2.78 native points**. On the matched outcomes with an actual native miss and positive supported F1 at stake, the wider probe reached **65.48%** ordering versus **70.83%** for the original margin. [Exact frontier](../../docs/research/NQ_NATIVE_CAPACITY.md#why-native-ordering-gave-little-safe-recovery)

## Document layout and layer access

On the same 288 QASPER papers, a BM25 span move cost **8.42 F1 points** and a copy cost **1.54**. The copy led a uniform copy by **0.74 points [−1.13, 2.60]**, lost **3.47 native abstention points** and increased median generation time from **2.34 to 2.60 s**. All 288 audited outputs and first logits matched their layout's uncached reference. [Copy versus move](../../docs/research/QASPER_BLIND_LAYOUT_TRANSFER.md#results-with-the-original-order-preserved)

A matched affine head with 512 features from multiple layers gained **0.76 points** on QASPER and **5.36** on Natural Questions over 512 final-state features with tail-32 attention. Both intervals include zero. A layerwise state swap measures signal use without refitting either head. [Locked layer-width comparison](../../docs/research/MULTILAYER_EVIDENCE_PROBE.md#held-out-hipergator-results) · [State exchange](../../docs/research/EVIDENCE_STATE_SWAPS.md)

## Formal verification and compute

Lean 4.23 checked 521 theorems across 42 modules with the pinned Mathlib and an axiom audit. The new results cover the ridge optimizer residual, sensitivity to the objective mixture, exact affine folding, the length-matching exchange, synchronous batch work, and equivalence of masked and cropped attention prefixes. The updated two-clock index preserves exact lookup after a write. The attention certificate bounds score errors from unfinished coordinate groups and proves a sufficient rejection rule. The finite-sample risk-control rule needs at least 99 exchangeable supported calibration papers for a one-point mean F1 bound even at zero observed loss. [Proof index](../../docs/research/FORMAL_VERIFICATION.md) · [Calibration risk derivation](../../docs/research/ABSTENTION_CALIBRATION_RISK.md)

The campaign reserved at most two Bala GPUs. The Bala allocation briefly reached three shared GPUs for 42 seconds when an unrelated L4 job started. One campaign shard was released, and subsequent GPU work used other allocations. [QASPER scheduler record](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-scheduling.json)
