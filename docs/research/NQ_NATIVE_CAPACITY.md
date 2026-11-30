# Capacity for another independent Natural Questions abstention study

Reserve 488 article identities from all earlier and already frozen Natural Questions comparisons. Also apply the known model-adaptation and SQuAD title and question exclusions. Scan all five official development shards. Retain only complete 257–8,128-token prompts with unanimously null labels or document-supported short answers with at least three agreeing annotations. Deduplicate identifiers, titles, normalized questions, and token digests. The audit leaves 989 independent article candidates. [Prior native comparison](NQ_FULL_CONTEXT_ANSWERABILITY.md) · [Capacity receipt](../../results/general_benchmarks_evidence_loss/nq-native-later-capacity.json) · [Builder and optimizer](../../scripts/count_kam_nq_native_capacity.py)

## Exact sign balance changes the matching problem

Each valid edge joins a supported and a native-null article within 32 tokens. A binary edge variable contributes one to each endpoint's usage, at most once. Its length-difference sign is −1, 0, or 1. Constrain the sum of these signs to zero and require an even count of zero edges. Maximize the number of edges. Read back the chosen endpoints and independently verify endpoint uniqueness, token distance, both sign counts, and parity. The MILP upper bound equals the feasible count at the 32-token tolerance in all three bands.

| Full prompt length | Eligible supported | Eligible null | Greedy pairs after sign balancing | Optimized balanced pairs within 32 tokens |
| ---: | ---: | ---: | ---: | ---: |
| 257–2,048 | 139 | 216 | 58 | 138 |
| 2,049–4,096 | 50 | 202 | 4 | 50 |
| 4,097–8,128 | 127 | 255 | 46 | 112 |

The combined 2K–8K sample admits **162** sign-balanced pairs at 32 tokens and **176** even at 128 tokens. The stricter 32-token design admits 300 across all three bands. Lean verifies that matching one positive length-difference pair with one negative pair gives a mean direction score of one half for any strictly monotone length-only score. Exact length ties each contribute one half. This controls a monotone length-ranking mechanism on the selected pairs. [Pair-direction proof](SufficiencyProbe.lean)

## Implication for the next native threshold test

The available long articles cannot support two cohorts with at least 96 native papers apiece. A mixed-depth design can allocate 32 short, 20 medium, and 48 long matched pairs to 100 calibration pairs, and 32 short, 16 medium, and 48 long matched pairs to 96 test pairs. Split the match into blocks of two by pairing opposite signs and grouping exact ties, so that every length band keeps zero net sign within each split. Report native abstention, supported F1, and ordering by band, with article-paired bootstrap comparisons. Retain the frozen first-token marker as the main comparator. Consider the full-width learned score after its independent evidence-edit result.

The resulting manifests fix 392 distinct article identities across calibration and test. The same disjointness holds for normalized questions, publisher IDs, and raw token digests. Each split and length band meets the specified count and length sign balance. The test token packet is committed by hash for release after cutoff selection. [Calibration commitment](../../results/general_benchmarks_evidence_loss/nq-native-calibration-manifest.json) · [Test commitment](../../results/general_benchmarks_evidence_loss/nq-native-test-manifest.json)

The 100-case calculation for pooled supported-risk calibration assumes an exchangeable population. Fixed allocation across these bands changes that assumption. Separately adding a worst-case loss in each of three equally weighted strata requires at least 297 calibration papers even when measured loss is zero. The current article supply supports a larger empirical test with subgroups. [Risk control and stratified sample floor](ABSTENTION_CALIBRATION_RISK.md#separate-augmentation-by-length)

## Locked native abstention comparison

Use the same three frozen answer-and-abstention checkpoints and 32-query Flash on HPG, with a batch of four and a 24-token greedy budget. Score native rejections by the exact `INSUFFICIENT` marker and supported answers using the pinned normalized text F1 and EM grader. Each ordinary response supplies one common outcome for replay of the original first-token margin, the 32-coordinate pair-only probe, and the exported 4,096-coordinate pair-only probe. Keep the QASPER fit weights fixed. A score at or above its cutoff forces abstention and suppresses that answer's F1 and EM. [Frozen full-width fit](NQ_WIDE_PROBE_CONFIRMATION.md) · [Runner and paired analysis](../../scripts/eval_kam_nq_native_wide.py)

Use the 100 calibration pairs to choose one shared cutoff per score across the frozen checkpoints. Maximize additional correct native rejections within one point of mean supported F1 loss and two points in any checkpoint. Break ties by lower mean F1 loss, fewer new supported abstentions, and the most conservative cutoff. Include the ordinary policy as a no-override option. Lock the choices before staging the 96-pair test token packet on HPG.

On test, report native abstention, supported F1 and EM, false abstention, and paired ordering of native and supported scores. Report each depth band and paired 95% intervals resampling matched pairs within depth bands and keeping the checkpoints together. Use the earlier native experiment's improvement gates for the wider probe. Against ordinary decoding, require five native points, a lower bound above zero, improvement in at least two checkpoints, and a supported F1 lower bound of at least −2 points. Against the calibrated first-token margin, require a positive lower bound on native recovery. [Prior native gates](NQ_FULL_CONTEXT_ANSWERABILITY.md)

### HiPerGator calibration lock

The cutoff lock at 7:35:13 AM Eastern on November 30, 2026, matched the independent workstation replay exactly. The test token packet was released on HPG at 7:35:40 AM. All calibration shards used RTX PRO 6000. The original margin chose no override. The projected probe recovered two of 300 native checkpoint–article outcomes at a 1.00-point supported F1 cost. The full-width probe recovered four at a 0.33-point cost. [Cutoff receipt](../../results/general_benchmarks_evidence_loss/nq-native-wide-choice.json) · [Calibration outcomes](../../results/general_benchmarks_evidence_loss/nq-native-wide-calibration-outcomes.json.gz)

### Frozen native test results

All 96 test pairs ran on RTX PRO 6000 across the same three checkpoints. The full-width cutoff recovered **one of 288 native outcomes from one article and one checkpoint**. It added two false abstentions on supported presentations. Native abstention increased **0.35 points [0.00, 1.04]**, and supported F1 fell **0.69 points [−1.74, 0.00]**. The probe cleared the −2-point F1 guardrail and missed the native recovery gates. The calibrated original margin and 32-coordinate probe produced the same test decisions as ordinary generation. [Test summary and by-band metrics](../../results/general_benchmarks_evidence_loss/nq-native-wide-summary.json) · [Test receipts](../../results/general_benchmarks_evidence_loss/nq-native-wide-test-outcomes.json.gz) · [Release and Slurm accounting](../../results/general_benchmarks_evidence_loss/nq-native-wide-test-release.json) · [Job accounting](../../results/general_benchmarks_evidence_loss/native-wide-suffix-repair-sacct.txt)

| Policy | Correct native abstention | Supported F1 | Supported EM | Supported false abstention |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 32-query Flash | 63.89% | 68.55 | 60.42% | 11.81% |
| Calibrated first-token margin | 63.89% | 68.55 | 60.42% | 11.81% |
| Calibrated 32-coordinate probe | 63.89% | 68.55 | 60.42% | 11.81% |
| Calibrated 4,096-coordinate probe | 64.24% | 67.85 | 59.72% | 12.50% |

The full-width score ranked native-null articles above their matched supported articles **81.25% [75.00%, 87.15%]** of the time. The original margin reached **85.94% [80.03%, 91.32%]** and the 32-coordinate score reached **53.13% [44.79%, 61.46%]**. The one native recovery was in the shortest band. In the 4K–8K band, all four policies had **60.42%** native abstention and **62.56** supported F1. Pairwise ranking improved with the wider readout, while the locked shared cutoff rarely improved the operating point. [Controlled evidence-edit transfer](NQ_WIDE_PROBE_CONFIRMATION.md#hipergator-transfer-results)
