# KAM evidence supervision on HiPerGator

November 28–29, 2026 · Overnight research handoff

This checkpoint includes verified results through 03:09 AM Eastern. The exact paired fit, candidate-free generation and full-reader cache tests are in progress.

**The evidence loss improved the trained binary selection task. Routed bridge coverage and downstream evidence use came apart.** With matched Flash and protected Llama-3 8B adapters, the protected 8K HotpotQA score increased 19.01 percentage points. Flash increased 33.46 points. A small lexical model reached 92.97% on the same evaluation with earlier text. A separate 2Wiki test showed that all-head direct supervision can give almost every audited query head its annotated bridge while making the endpoint choice worse with either reader. [Matched experiments](../../docs/research/EVIDENCE_LOSS.md) · [Lexical control](../../docs/research/ENDPOINT_SHORTCUT_BASELINE.md) · [Direct routing](../../docs/research/DIRECT_ROUTE_SUPERVISION.md)

## Matched primary results

| Panel | Policy in training and inference | Endpoint weight 0 | Endpoint weight 0.25 | Paired difference |
| --- | --- | ---: | ---: | ---: |
| Fresh HotpotQA, 8K · 256 questions | Protected | 48.57% | 67.58% | +19.01 points [13.54, 24.48] |
| Fresh HotpotQA, 8K · same questions | Flash | 46.74% | 80.21% | +33.46 points [27.47, 39.19] |
| PG-19, 4K · 23 books | Protected | 11.8016 PPL | 11.8435 PPL | +0.36% |
| PG-19, 8K · same books | Protected | 11.8679 PPL | 11.9220 PPL | +0.46% |

Each effect pairs the same three seeds. Adaptation uses 128 HotpotQA questions balanced by linked status, a common frozen Flash teacher and matched PG-19 exposure. Both inference policies score all 12 checkpoints. Mirrored accuracy compares the signed answer margin across both A/B presentations, with a tie scored as a failure. The locked primary interval resamples question families conditional on the fitted seeds. The +5-point threshold, positive interval and multiple positive seeds all passed. [Training and evaluation ledger](../../docs/research/EVIDENCE_LOSS.md#hpg-result-and-decision)

## Does the result generalize?

| Diagnostic | Result |
| --- | --- |
| Removing the earlier HotpotQA bridge at matched input length | The protected 8K adaptation gain persisted at +36.81 points. |
| Earlier-passage MuSiQue intervention | The protected 8K sensitivity interaction was −0.69 points [−8.33, +6.94]. Flash increased the earlier-bridge margin sensitivity by 0.154 logits [0.075, 0.238]. |
| Independent 2Wiki, 128 questions | Protected endpoint supervision was +11.46 points at 4K and −9.38 at 8K, all three seeds reversing direction. |
| Second independent 2Wiki, 128 questions | Direct all-head supervision gave 99.65% bridge-block coverage at 8K versus 30.96%, while protected mirrored accuracy fell 11.72 points [−19.01, −4.17]. Flash accuracy also fell with the same weights. |

On the harder native MuSiQue challenge, 128 two-hop questions had lexically similar endpoint candidates. The earlier-aware lexical control reached 59.38%. Protected endpoint supervision improved accuracy by 16.93 points at 4K [9.31, 24.44] and 1.04 at 8K [−7.47, 9.55]. Flash inference regained 15.89 points at 8K on the same six weights [7.34, 24.72]. The whole 8K protected result gives no clear accuracy benefit in this panel. [Native MuSiQue](../../docs/research/MUSIQUE_LEXICAL_CHALLENGE.md)

On the second 2Wiki panel, moving the same bridge by 512 tokens reduced route-trained protected 8K hits from 99.66% to 24.76%. The paired difference in this drop versus endpoint-only routing was −61.93 points [−64.28, −59.46]. Route-trained mirrored accuracy remained lower than endpoint-only at both positions. A fixed training-selected pin improved 4K early-bridge accuracy by 4.43 points [0.52, 8.33] and the 8K interval included zero. [Bridge-shift and static-pin controls](../../docs/research/DIRECT_ROUTE_POSITION_TEST.md)

![Paired endpoint supervision effects by corpus and mirrored accuracy versus bridge-hit rate before and after relocation](../../results/general_benchmarks_evidence_loss/evidence-transfer-position.png)

Varying the bridge position during training recovered 42.72 points of shifted 8K 2Wiki coverage, from 24.76% to 67.48% [40.63, 44.72]. The same route-supervised adapter scored 44.27% on the endpoint versus 51.56% with matched endpoint-only training. This −7.29-point difference [−13.81, −0.78] failed noninferiority. The result distinguishes learning to locate the evidence from learning to use it. [Position-diverse fits](../../docs/research/DIRECT_ROUTE_POSITION_TRAINING.md#matched-hpg-results)

The two held-out 2Wiki panels have separate training and prior-panel exclusions. Supplied-passage endpoint classification, standard native multiple-choice accuracy and language-model perplexity answer different questions. [Evidence edits](../../docs/research/EVIDENCE_LOSS_MECHANISM.md) · [2Wiki transfer](../../docs/research/EVIDENCE_LOSS_TWOWIKI_TRANSFER.md)

Native four-option QuALITY produced 59.22% → 59.14% rotation-balanced accuracy with protected training and inference. The paired change was −0.07 points [−2.14, +1.99]. Switching the same fitted weights to Flash gave +2.06 points [0.07, 4.06] and 71.31% final accuracy. The larger gains in original option order and changed A/B slot mass show why both metrics matter. [Native four-option result](../../docs/research/EVIDENCE_LOSS_QUALITY_TRANSFER.md)

On 66 native MuSiQue-Full pairs at two through four hops, the 8K protected adapter identified 98.48% of supported versions and 0.00% of incomplete versions after endpoint supervision. Balanced accuracy was 49.24% versus 50.25% control. Flash was also near chance on the balanced task. This is a separate native-label sufficiency task, with paired contexts that vary other distractors. [Answerability results](../../docs/research/MUSIQUE_NATIVE_ANSWERABILITY.md)

![Paired QuALITY accuracy effects by answer order and MuSiQue-Full accuracy by supported versus incomplete label](../../results/general_benchmarks_evidence_loss/native-transfer.png)

## Does the route follow the question?

| Controlled change | Coverage or relevance | Mirrored endpoint accuracy |
| --- | --- | --- |
| Varying training positions, with a native MuSiQue bridge moved 1,536 tokens | Far 8K hits 3.72% → 63.04% vs fixed route training, +59.32 points [57.93, 60.70] | Varied endpoint-only → varied route 55.21% → 43.23% protected and 55.21% → 43.75% Flash |
| Supervise only the best four heads at the high dose | Far 8K hits 32.73%, versus 63.04% for varied all-head | 54.17% vs 55.21% for varied endpoint-only. Both noninferiority gates failed. |
| Swap a real bridge and background at the same two sites | Varied all-head within-site content preference +40.70 points [37.99, 43.24]. Varied endpoint-only +2.42. | Varied all-head 46.35% / 49.48% versus 51.04% / 51.56% under the two positions. |
| Keep two genuine bridges and switch the question and terminal candidates | Supervision effect +1.17 points [0.20, 2.07] for both cues, −0.09 [−0.40, +0.12] for the question alone, +1.25 [0.32, 2.26] for candidate text alone | 63.28% → 51.04% on matched questions and candidate pairs. |

The strongest learned behavior was finding a bridge-like passage put in a new position. Choosing the bridge for a changed question produced little gain in the two-genuine-bridge fixture. The next controlled training comparison should make both kinds of passage equally plausible and train on the question independently of the final answer candidates. [Native displacement](../../docs/research/MUSIQUE_ROUTE_POSITION_TRANSFER.md) · [Head-count factorial](../../docs/research/POSITION_FOUR_HEAD_SUPERVISION.md) · [Content swap](../../docs/research/ROUTE_CONTENT_CROSSOVER.md) · [Question and candidate factorial](../../docs/research/ROUTE_QUERY_SPECIFICITY.md)

Direct question-only supervision on 64 two-bridge fitting pairs increased held-out native MuSiQue route preference by only 0.17 points [−0.03, +0.43], below the prespecified 10-point criterion. The 8K protected endpoint result was 52.34% → 50.00%, with the lower bound −6.89 points below the −5-point limit. HotpotQA changed 65.89% → 67.58% and PG-19 perplexity rose 0.15%. [Question-only fit](../../docs/research/QUESTION_CONDITIONED_ROUTE_TRAINING.md#matched-hpg-results)

The independent 20-pair 2Wiki test estimated +0.23 points [0.03, 0.42]. It also missed the +10-point rule and had one near-zero negative seed. [Independent question-only confirmation](../../docs/research/QUESTION_ROUTE_2WIKI_CONFIRMATION.md#matched-hpg-confirmation)

The same weights replayed their original routes exactly. The native gold and rival hit rates rose together, while differentiable bridge preference stayed near 50%. Keeping the same earlier passages at fixed sites and shortening 8K to 4K raised both absolute hit rates. The word-overlap control picked the right one of the two marked bridges on 97.66% of native views, which makes an explicit question relevance control feasible. [Score and cutoff diagnostics](../../docs/research/QUESTION_ROUTE_SCORE_FRONTIER.md#matched-hpg-results)

With the shortlist held fixed, boosting the layer-24 bridge by five points of softmax mass gave a signed-margin difference of −0.00033 [−0.00846, +0.00781] against an equal boost to matched neighboring tokens. This one-layer test found no clear downstream advantage for the selected bridge. [Post-selection mass intervention](../../docs/research/GROUPED_READ_MASS.md)

![Bridge hits across shifts, content and question cue contrasts, and native answerability scores with strict and fair tie counting](../../results/general_benchmarks_evidence_loss/routing-diagnostics.png)

## Does direct answerability training help?

Dedicated native MuSiQue-Full supervision fit 128 pairs and evaluated 116 disjoint pairs. At 8K, protected correct rejection rose from 2.87% to 21.26% and strict balanced accuracy fell from 50.72% to 39.37%. Exact BF16 ties rose from 3 to 172 out of 696. Giving ties half credit yields 50.93% → 51.72%, and the within-question rank changed from 50.29% to 52.59%. Binary label NLL ended at 0.6938, close to the uniform-prediction value. PG-19 perplexity barely moved, from 11.8713 to 11.8648. [Dedicated native-label experiment](../../docs/research/NATIVE_SUFFICIENCY_TRAINING.md)

The same native panel was separable with inexpensive lexical features. A fitted question-match and document-coverage scorer reached 77.59% within-pair rank, 25.00 points above the three-seed protected 8K fit [16.35, 33.47]. Title links raised strict balanced accuracy to 61.64%. The data support ranking better than the tested neural fit did. Publisher negatives can change other paragraphs, so the exact one-support intervention is a separate test. [Lexical control](../../docs/research/NATIVE_SUFFICIENCY_LEXICAL_CONTROL.md)

On the separate exact-deletion panel, the original endpoint-supervised adapter ranked the complete context ahead of the deletion in 69.72% of compact 1K pairs and 54.44% at 8K with the evidence near the choice. The second result missed the registered 60% target and its interval versus chance included zero. In 24 of the 60 pairs, another passage still contained the removed premise's literal witness. [Exact support-deletion results](../../docs/research/MUSIQUE_SUPPORT_DELETION.md)

Holding the BF16 states fixed and recomputing the signed output in FP64 recovered 14.08 strict accuracy points [11.65, 16.53] and removed all 172 ties at 8K. The exact late-8K protected rank remained 51.11%. A lexical scorer trained on 54 different exact deletions ranked 68.33% on the same 60 questions, or 75.00% without a duplicate literal witness. [Precision and exact lexical isolation](../../docs/research/SUFFICIENCY_READOUT_PRECISION.md#matched-hpg-results)

A family-cross-fitted FP64 cutoff changed native protected balanced accuracy from 53.45% to 50.86%. Choosing a cutoff to maximize both-version correctness with the test labels exposed reached 25.00%. A threshold fitted on all native pairs improved disjoint exact-deletion balanced accuracy by only 0.56 points [−2.92, +3.91]. [Threshold calibration](../../docs/research/SUFFICIENCY_THRESHOLD_CALIBRATION.md#matched-results)

On 64 independent QuALITY articles, a fixed label-free position correction reduced NLL from 1.4285 to 1.3675, but missed both accuracy criteria. The matched change in one-order accuracy was 47.92% → 47.66%. [Independent QuALITY calibration](../../docs/research/QUALITY_SINGLE_ORDER_CALIBRATION.md)

## Runtime

The matched RTX PRO 6000 training loops processed 9,271 and 9,201 input tokens/s for Flash control and evidence supervision, and 7,923 and 7,847 for protected control and evidence supervision. Peak allocation was approximately 31.25 GiB. The protected training path was slower at matched exposure. [Training throughput receipts](../../docs/research/EVIDENCE_LOSS.md#hpg-result-and-decision)

At 8K, protected-first margin gating reduced synchronized mean reader latency by 33.88% with a single request in flight. The median went from 819.54 to 413.12 ms and the p95 from 820.54 to 826.52 ms. The held-out score moved from 67.58% with always-mirrored protected reading to 66.67% at 1.30 expected forwards. The same-count Flash-second-pass replay reached 69.08% on the same HotpotQA panel. [Measured single-request timing](../../docs/research/SINGLE_PRESENTATION_CALIBRATION.md#measured-8k-hpg-latency) · [Cross-runtime replay](../../docs/research/EVIDENCE_CROSS_RUNTIME_FALLBACK.md)

The BF16 protected runtime and a distinct dispatch build passed the finite prefix mutation and truncation checks. Feed-forward contributed 56.4–70.7% of the CUDA time that could be attached to labeled operators. Changing the feed-forward gate/up matrices to a packed view preserved all sampled logits, increased peak allocation by about 24%, and produced no consistent prefill improvement. [GPU precision and attribution](../../docs/research/EVIDENCE_SYSTEM_DIAGNOSTICS.md)

At eight simultaneous 8K requests, protected gating raised throughput from 1.23 to 1.88 requests/s, reduced p95 from 6.51 to 4.98 s, and reduced peak incremental allocation from 14.57 to 7.29 GiB versus full mirroring. With one request in flight, a Flash second pass raised the protected gate's p95 from 827.02 to 868.45 ms at the same fallback count, while improving accuracy in the full replay. These timings use tokenized inputs resident on the device and one arrival group at a time. [Batched timings](../../docs/research/EVIDENCE_BATCHED_SERVING.md) · [Mixed-runtime timings](../../docs/research/EVIDENCE_CROSS_RUNTIME_FALLBACK.md)

The original fused SwiGLU candidate failed bitwise parity on 508 of 65,280 gate values at unit multiplier. Integer nearest-even rounding of the tiniest values removed those differences. On the separate three-way retest, both allocating and gate-reusing fusion matched all 587,520 gate-and-scale combinations per shape, all sampled native activations and 128 sampled output logits. Reusing the ephemeral gate improved warmed full-prefill median by 1.92–2.55% and reduced incremental peak allocation by 17.05–17.15%. These are device and software gains for both readers. [Proof and GPU retests](../../docs/research/EVIDENCE_SYSTEM_DIAGNOSTICS.md#reusing-the-gate-buffer)

Across eight simultaneous requests, buffer reuse preserved all 96 decision margins and gate choices per policy. Protected fallback throughput increased from 1.872 to 1.909 requests/s, p95 fell from 4.978 to 4.881 s, and incremental peak fell from 7.29 to 6.04 GiB. The mixed Flash fallback showed similar hardware gains, with a slightly slower full batch than the fully protected fallback. Separately, integer-packed top-k passed every sampled route and read parity check but increased median routing CUDA time by 21.60–68.16%. The faster measured selector was the original repeated reduction. [Gate-buffer serving retest](../../docs/research/EVIDENCE_BATCHED_SERVING.md#in-place-feed-forward-retest) · [Packed priority benchmark](../../docs/research/PACKED_ROUTE_TOPK.md)

The shared-route kernel verified all tested BF16 read values against an explicitly expanded reference table. At 4×8K it reduced isolated route construction wall time from 0.1112 to 0.0930 ms, and complete prefill from 1,605.02 to 1,603.09 ms. The 0.12% full-model change missed its 1% speed target. [Shared-route fidelity and timing](../../docs/research/SHARED_BLOCK_ROUTE.md)

CUDA graph replay with the same gate-reusing 4×8K protected path changed p50 from 1,590.31 to 1,590.22 ms. It missed the 2% target in all four Flash and protected comparisons. The original 4×4K check identified an output-projection discrepancy on bitwise identical hidden states. Preserving the original one-token dimension restored exact parity. Corrected protected replay at 4×4K was 788.43 ms versus 789.50 ms for eager. Gate reuse lowered graph reservation by 0.88 GiB within each reader. [CUDA graph comparison](../../docs/research/CUDA_GRAPH_PREFILL.md#hpg-results)

In a single attention layer, reusing completed mean keys and refreshing the route only at tile boundaries reproduced all 14,376,960 audited prefill outputs. The 4×8K cached trace fell from 3.186 to 1.548 ms versus Flash and added 5.03 MiB of resident state. The trace includes key/value writes and route work. [Cached decode](../../docs/research/CACHED_PROTECTED_DECODE.md#hpg-fidelity-and-latency)


## What Lean guarantees

The public index links all 312 audited statements to exact source and kernel assumptions. The compiler used Lean 4.23.0 and pinned Mathlib, with warnings treated as errors. The axiom audit found only standard Lean axioms. The audited results cover the affine binding ceiling and bias-free SiLU witness, normalized score geometry and rank, exact causal selection and accumulation, finite-budget approximation, conditional margin transfer, and isolated-objective convergence. New results show that a router-only direction has zero read derivative inside a strict selection gap, static pins have a coverage limit under translated placements, and signed downstream head contributions can reverse a correct answer when coverage increases. The one-step auxiliary-gradient theorem is conditional on a quadratic task-loss bound. Current natural-text transfer and the full shared-parameter AdamW trajectory remain empirical. [Lean proof index](../../docs/research/FORMAL_VERIFICATION.md)

Four concrete consequences connect the proofs and measurements.

- On uniform hidden second addresses, a fixed read budget of \(k\) out of \(m\) gives expected accuracy at most \((1+k/m)/2\) for fair payload bits when missed addresses leave identical observations. The bound is sharp in this model. A second adaptive read given the pointer recovers the bit. With \(n\) equally likely payloads, the sharp ceiling becomes \(h+(1-h)/n\) for hit probability \(h\). [Fixed-mask accuracy](../../docs/research/FixedMaskRisk.lean)
- Under a fixed attention mask, a common increase in bridge logits improves its grouped loss. Its effect on the signed projected read has the sign of the bridge mean minus the other values' mean. This gives a mechanism by which better routing and a worse read can coexist. [Grouped read derivative](../../docs/research/RouteSupervision.lean)
- A deterministic causal route depends on the tile seed and eligible earlier keys. Changing only an interior row of a tile leaves that row's route unchanged. The exact encoder and BF16 check have separate specifications. [Prefix and tile proofs](../../docs/research/PrefixRouting.lean)
- Sharing the first tile's route with the second tile in each block preserves the causal dependencies and halves logical proxy score evaluations at complete block widths. At 8K the count goes from 64,008 to 32,004 per head. That count excludes GPU launch and memory costs. The active-list proof also verifies that the mandatory block-zero slot leaves exactly the top five nonzero older blocks in the eight-slot policy when those candidates fill all flexible slots. [Sharing and prefix proof](../../docs/research/PrefixRouting.lean) · [Exact work count](../../docs/research/RoutingWork.lean)

The exact top-set certificate turns bounded query and key drift into a score margin test. Sharp two-key constructions show that the strict twice-error threshold can fail at equality, and that different outputs yield a discontinuity at the tie. The exact two-key soft read instead has derivative one quarter of its projected value difference at a tie, and its error from the hard read is the rejected softmax mass times the absolute value gap. If the reader is exactly prefix-causal, deterministic greedy decoding writes the same token at every step under arbitrary future padding, including the same EOS positions. Grouped max-pooling preserves the uniform error magnitude. The model's real-world drift radii still have to be established for each application. A conservative finite rank rule includes every tie in the upper-tail count, and the fraction of items with valid per-item erosion certificates lower-bounds paired target accuracy. A known change of population weights weakens that lower bound by at most their total variation on the same support. [Tie-aware calibration and coverage](../../docs/research/CalibrationRank.lean) A separate optimizer proof shows eventual finite-panel margin attainment when the frozen signed strengths are positive and the only trainable parameter is their common scalar. The paired-loss derivative and threshold theorems distinguish same-question discrimination from one shared accept/reject decision. A perfect shared cutoff exists exactly when the greatest incomplete score is below the smallest complete score. [Route stability](../../docs/research/HardRouterStability.lean) · [Convergence and paired loss](../../docs/research/EvidenceLoss.lean)

The protected and Flash runtime comparisons here keep Llama's pretrained dot-product score and compare key selection and training supervision. The explicit nonlinear binding witnesses are separate representation theorems. General natural-text superiority, end-to-end BF16 equivalence or full-network convergence require their own evidence.

## Audit trail

The benchmark scorecard links the public reports, exact signed outcomes, protocol and data hashes, GPU timing receipts, and the paired summarizers. Slurm account checks count allocated GPUs across the entire Bala account. A separate account user's job briefly raised Bala's total to three. The monitor released the campaign's own GPU and the next snapshot returned to two. Eligible UF-DSI and UF-SPS slots ran the same device class where available. [Scorecard](../../docs/research/BENCHMARKS.md) · [Reassessed research plan](../../docs/research/RESEARCH_PLAN.md)
