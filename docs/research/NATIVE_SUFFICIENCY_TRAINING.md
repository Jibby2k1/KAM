# Does dedicated answerability supervision help at 8K?

HotpotQA endpoint supervision transferred poorly to native paired answerability. A one-support deletion produced a rank signal at 1K, and the signal weakened at 8K even when the candidates preceded the choice. Fit the answerability labels directly while preserving identical input exposures in the comparison. [Native answerability](MUSIQUE_NATIVE_ANSWERABILITY.md#matched-hpg-results) · [Exact support deletion](MUSIQUE_SUPPORT_DELETION.md#matched-hpg-results)

Use publisher MuSiQue-Full train pairs for fitting and development pairs for evaluation. Exclude the prior 66 native pairs and their visible documents, common HotpotQA training documents and title hashes, and overlapping question families, normalized wording, and native document keys across the new splits. Fit selection follows the frozen evaluation selection. Keep both publisher versions with 20 native passages, and require a literal witness for every annotated support in the truncated complete version. Additional reference passages are drawn within each split and exclude known answer terms. Record which support steps and whether the terminal document are absent. The publisher's paired contexts may differ elsewhere.

The first source audit required exactly one earlier support absent with the terminal retained. It admitted 85 two-hop and 23 three-hop fit pairs and 37 two-hop and 18 three-hop test pairs. That failed the target of 64 per depth, so the second source audit admits any publisher-incomplete version with an annotated support absent. It keeps the same disjointness rules. Attempt to admit 64 pairs per depth in each split after exact tokenizer checks. A smaller balanced evaluation would be documented before fitting. Earlier-only and terminal-missing strata remain separate descriptive checks. No score influenced source or input eligibility.

Use the same three original protected endpoint-supervised seeds as warm starts. Restart the optimizer identically for each pair. Cross a native answerability loss coefficient of 0 and 0.25, preserving the same PG-19 and frozen Flash KL objective, exposures, width assignments and both A/B presentations. Balance 4K and 8K questions within the training schedule. Evaluate frozen resulting checkpoints at both widths and under both attention policies. Report balanced accuracy, correct rejection of incomplete contexts, both versions correct, within-question ranking, and PG-19 perplexity. Count ties against hard accuracy.

The primary contrast is 8K protected balanced accuracy. Require an increase of at least five percentage points versus the matched control, a family-paired 95% lower bound above zero and at least two positive seeds. Report whether the lower bound for matched correct rejection is above zero. Use the prespecified fit and evaluation gates before interpreting any result.

## Frozen post-tokenization counts

HPG CPU job 53285586 found 81 eligible fit pairs in each depth and 86 two-hop and 58 three-hop test pairs. Freeze 64 per depth for fitting and 58 per depth for evaluation. Keep the exact tokenization and disjointness checks. The amended gate allows as few as 48 eligible test pairs per depth and preserves the planned 128 training updates. No neural run began before this change.

The fitting set has 128 pairs in 100 families, including 99 incomplete versions with a missing terminal support. The test has 116 pairs in 83 families, including 86 with a missing terminal support. Report the other 30 test pairs separately. The revised CPU receipt reads the original manifests byte-for-byte. [Strict source audit](../../results/general_benchmarks_evidence_loss/native-sufficiency-strict-source-audit.json) · [Broader source audit](../../results/general_benchmarks_evidence_loss/native-sufficiency-source-audit.json) · [Frozen input certificate](../../results/general_benchmarks_evidence_loss/native-sufficiency-input-audit.json) · [Test manifest](../../results/general_benchmarks_evidence_loss/native-sufficiency-test-manifest.json)

## Matched HPG results

Both width pilots, six matched fits and six evaluations completed. The primary 8K protected balanced-accuracy criterion failed. Correct rejection increased by 18.39 points [13.66, 23.36], while correct acceptance dropped by 41.09 points. Balanced accuracy fell in every seed, with deltas −14.66, −14.66 and −4.74 points. Intervals condition on the three seeds and resample the 83 question families.

| Width and inference policy | Balanced accuracy, control → fit | Correct rejection, control → fit | Paired complete-context rank, control → fit | PG-19 perplexity, control → fit |
| --- | ---: | ---: | ---: | ---: |
| 4K protected | 47.56% → 32.04% | 38.51% → 35.06% | 41.52% → 48.28% | 11.8027 → 11.8108 |
| 4K Flash | 49.43% → 43.25% | 49.43% → 72.99% | 57.04% → 56.18% | 10.7178 → 10.7138 |
| 8K protected | 50.72% → 39.37% | 2.87% → 21.26% | 50.29% → 52.59% | 11.8713 → 11.8648 |
| 8K Flash | 50.00% → 36.06% | 6.61% → 45.69% | 55.03% → 54.31% | 10.4747 → 10.4768 |

At 8K protected, the primary accuracy change was −11.35 points [−14.71, −7.98]. Both versions correct rose from 2.87% to 9.77%, and binary label NLL dropped from 0.8472 to 0.6938, close to the 0.6931 uniform-prediction value. The earlier-only subset also lost 11.67 points of balanced accuracy [−19.44, −4.30]. The 4K and Flash results show that the strict accuracy decline extends across both widths and readers.

A post-result audit found 3 versus 172 exact mirrored ties out of 696 primary decisions. The median absolute mirrored margin fell from 1.50 to 0.125 logits. Giving each tie half credit yields 50.93% versus 51.72% on the 8K protected panel. This leaves the registered strict result and shows why the sign and rank metrics deserve a separate precision check. [Paired summary](../../results/general_benchmarks_evidence_loss/native-sufficiency-summary.json) · [Hashed receipts](../../results/general_benchmarks_evidence_loss/native-sufficiency-outcomes.json.gz) · [Precision follow-up](SUFFICIENCY_READOUT_PRECISION.md)
