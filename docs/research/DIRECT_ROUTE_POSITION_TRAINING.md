# Can position-diverse training make the router follow the bridge?

The 512-token bridge shift reduced 8K all-head route coverage from 99.66% to 24.76%. Endpoint-only coverage lost 12.97 points under the same edit. This follow-up varies position in both training arms while holding the reader, supervision labels and text exposures fixed. [Measured bridge shift](DIRECT_ROUTE_POSITION_TEST.md#hpg-result)

Rebuild the 128 original 4K HotpotQA training pairs from their pinned source and verified earlier-bridge offsets. Move the whole labeled earlier passage using an exact token permutation. For each seed, balance the shifts 0, 128, 256, 384, 640, 768 and 896 within both linked strata using a deterministic question-ID ordering. Keep the same position in the two answer orders and in both training arms. This excludes the test intervention of 512 tokens. The gold route blocks move with the annotation. The fit keeps every question, token multiset and endpoint suffix, the PG-19 batches, frozen Flash teacher, learning rate and 0.25 endpoint coefficient. Cross direct route weights 0 and 0.1 with the same three seeds, after matched three-step pilots.

Evaluate under Flash and protected attention on the locked second 2Wiki panel with the early and shifted layouts at 4K and 8K. Measure actual bridge hits over the original layer and head set, mirrored endpoint accuracy, and held-out PG-19 perplexity. Use the existing fixed-placement checkpoints as the historical fit controls. No checkpoint selection uses the held-out positions.

The primary routing diagnostic is the change in shifted 8K bridge-hit fraction relative to the original all-head route fit. Credit a practical recovery if the increase is at least 15 points, the paired 95% question-family interval is above zero, and at least two seeds improve. Compare the route-trained shifted endpoint accuracy with the position-diverse endpoint-only control. Report noninferiority only if the lower paired confidence bound exceeds −5 points. Treat recovery of routing and recovery of downstream choice as separate outcomes.

## Input audit

HPG CPU job 53270716 verified all 128 original training questions, both A/B orders and each allowed shift. Every new input preserved the exact token multiset and endpoint suffix. The original anchor block labels agreed with the independent earlier audit. Lean verifies the token permutation, the unchanged query and suffix, and the new evidence offset under the supplied segmentation. [Exact relocation proof](TokenRelocation.lean) [Frozen token spans and seed assignments](../../results/general_benchmarks_evidence_loss/route-position-training.json)

## Training-only position control

Exhaustive enumeration of fixed five-block subsets hits 128 of 128 original training questions using only four distinct positions. Under the frozen varied placements, the best shared five-block mask hits 63, 61 and 62 of 128 questions in the three seed assignments, respectively. The singleton empirical entropy over 119 questions rises from 0.954 nats to 2.635, 2.661 and 2.637 nats. Lean verifies that entropy is the minimum expected cross-entropy for a fixed predictor on these singleton labels. This static routing reference shares one mask across all questions and heads. It does not bound a head- or content-dependent router, or loss on targets spanning multiple blocks. [Proof](PositionalLoss.lean) · [Exact train-only audit](../../results/general_benchmarks_evidence_loss/route-position-prior.json)

## Matched HPG results

| Width and position | Protected bridge hits, fixed → varied route training | Paired coverage change, points [95% interval] | Mirrored accuracy, varied endpoint-only → varied route | Paired accuracy change, points [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| 4K early | 99.92% → 91.15% | −8.77 [−9.78, −7.80] | 58.59% → 51.30% | −7.29 [−12.50, −2.34] |
| 4K shifted | 24.63% → 81.72% | +57.09 [+54.78, +59.32] | 58.33% → 51.82% | −6.51 [−11.72, −1.04] |
| 8K early | 99.66% → 77.48% | −22.18 [−22.84, −21.52] | 47.40% → 43.75% | −3.65 [−9.64, +2.34] |
| 8K shifted | 24.76% → 67.48% | +42.72 [+40.63, +44.72] | 51.56% → 44.27% | −7.29 [−13.81, −0.78] |

Shifted 8K coverage passed the recovery criterion in all three seeds. Hits were 25.29%, 87.41% and 89.73% at layers 8, 16 and 24 after varied route supervision. Shifted 8K protected endpoint accuracy failed the noninferiority criterion. Its decline was −13.54 points [−22.92, −4.17] on linked questions and −1.04 [−10.42, +7.81] on unlinked questions. With Flash inference on the same varied fits, shifted 8K accuracy was 54.43% → 48.96% (−5.47 points, with a 95% interval up to zero). Varied protected training raised 8K protected PG-19 perplexity from 11.9143 to 11.9537 when direct route supervision was added.

Training on varied positions made the learned route less dependent on the original position. More bridge blocks in the shortlist did not recover the answer score. The next mechanism test changes the final query's attention mass inside its existing shortlist to separate route coverage from how the selected values affect the answer. [Full numerical outcomes](../../results/general_benchmarks_evidence_loss/position-training-summary.json) · [Original evaluation receipts](../../results/general_benchmarks_evidence_loss/position-training-outcomes.json.gz)

HPG GPU jobs 53270971, 53273563, 53273758, 53273841, 53273974, 53273975 and 53274861 completed the position-diverse pilots, fits or evaluations.
