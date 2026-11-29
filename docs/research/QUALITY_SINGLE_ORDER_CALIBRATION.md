# Can one forward recover the four-order QuALITY score?

On the 452-question QuALITY development panel, Flash endpoint supervision improved original-order accuracy more than rotation-balanced accuracy. Protected training and inference produced little balanced change. This follow-up tests whether a fixed answer-slot correction transfers to new intact articles. [Matched endpoint supervision](EVIDENCE_LOSS_QUALITY_TRANSFER.md#matched-hpg-results)

Estimate four additive slot offsets for each frozen checkpoint and inference runtime without using answers. Center the logits within each presentation, average over the four cyclic presentations, and then average the terms within article and across the 113 development articles. Each answer text occupies each slot exactly once. At evaluation, subtract that frozen vector from the logits in the original order. Lean verifies exact cancellation under a stable content score, additive fixed slot bias and arbitrary shared presentation shifts, and bounds the effect of additional per-score errors on the balanced ranking. [Finite rotation proof](ChoiceRotation.lean)

Freeze 128 questions from 64 publisher train-member articles used as evaluation-only data for these adapters. Exclude the entire publisher development member by article ID and normalized article text and exclude both earlier SmolLM2 train-member panels. Keep one publisher-hard and one other question per article, chosen by fixed hashes from the intact articles with unpadded prompts between 1K and 8K. Lock offsets and membership before neural scoring. Reuse the six protected-trained checkpoints and both inference policies, comparing original, one-forward calibrated, and four-forward rotation-balanced accuracy and NLL at exactly the same questions. Report hard and other questions and all four gold positions. Resample articles conditional on the fitted seeds.

The primary contrast is one-forward calibrated versus original order for endpoint-supervised protected inference. Require at least +2 percentage points, a paired 95% lower bound above zero and positive effects in at least two seeds. Separately, require the paired lower bound against four-order accuracy to exceed −3 points for noninferiority. A fixed offset can correct a shared slot preference. The experiment measures the remaining gap when content changes its score with the presentation. The one- and four-forward counts are architectural costs for this benchmark. Timing remains a separate measurement.

HPG CPU job 53279259 admitted all 64 articles and 128 questions. [Fixture eligibility](../../results/general_benchmarks_evidence_loss/quality-order-eligibility.json) · [Frozen holdout manifest](../../results/general_benchmarks_evidence_loss/quality-order-manifest.json) · [Frozen offset vectors](../../results/general_benchmarks_evidence_loss/quality-order-calibration.json)

## Matched HPG results

All fits trained under protected attention. The two evaluation policies used exactly the same questions and logits for the original and calibrated decisions.

| Fit objective and inference | Original accuracy | Calibrated one-forward accuracy | Four-order accuracy | Original → calibrated NLL |
| --- | ---: | ---: | ---: | ---: |
| Control, Flash | 55.21% | 58.33% | 58.85% | 1.2465 → 1.0971 |
| Control, protected | 45.31% | 46.35% | 45.31% | 1.5226 → 1.4147 |
| Endpoint CE, Flash | 60.68% | 62.24% | 61.20% | 1.1072 → 1.0450 |
| Endpoint CE, protected | 47.92% | 47.66% | 48.96% | 1.4285 → 1.3675 |

The primary accuracy change was −0.26 points [−3.13, +2.60]. Compared with balanced rotation averaging, calibrated accuracy changed −1.30 points [−7.55, +4.95]. Both accuracy criteria failed. The primary NLL improved by 0.0611 nats [0.0240, 0.0987], while four-order NLL remained 0.1556 nats lower [0.0438, 0.2725]. The same direction of NLL improvement versus the original order held in all four comparisons. The frozen correction improved probability quality, with uncertain effects on which answer wins. HPG jobs 53274861, 53278526, 53281540, 53281705, 53281729 and 53281984 completed the six checkpoint tests. [All scores and paired intervals](../../results/general_benchmarks_evidence_loss/quality-order-summary.json) · [Original score receipts](../../results/general_benchmarks_evidence_loss/quality-order-outcomes.json.gz)
