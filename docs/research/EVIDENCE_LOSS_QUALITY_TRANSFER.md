# Does binary evidence supervision transfer to native four-option reading?

The endpoint supervision experiment trains on paired A/B choices from HotpotQA. The strong same-format gains and 2Wiki length reversal make a format transfer test appropriate. Reuse the 452-question QuALITY development panel of 113 intact articles. It was previously used to compare inference policies. The current adapters received HotpotQA and PG-19 updates only. Keep all four original choices, questions, article text, unpadded lengths and cyclic orders fixed. [Existing QuALITY fixture and scoring](NATIVE_LONG_DOCUMENT_QA.md)

Evaluate all 12 frozen checkpoints. Cross Flash and protected training, zero or nonzero endpoint supervision, and three seeds. Score both inference runtimes for the full article. Also use Flash for the matched question-only prompt, once per checkpoint. Reuse the established rotation-balanced evaluator and strict tie handling. Report standard original-order accuracy, balanced accuracy, all-four-orders accuracy, four-choice NLL, and the probability mass the unbalanced logits assign to slots A and B. The latter diagnoses transfer of the trained response format. Resample articles conditional on the three seeds and report publisher-hard and width cohorts separately.

The primary contrast is endpoint supervision versus its matched control for protected training and protected inference on the complete frozen article panel. The fixed Flash inference and question-only scores distinguish general answer selection from the effect of making the full article available.

## Matched HPG results

| Training / article inference | Original order, control → endpoint CE | Rotation-balanced, control → endpoint CE | Balanced change, points [95% interval] | All four orders correct, control → endpoint CE |
| --- | ---: | ---: | ---: | ---: |
| Flash / Flash | 59.66% → 69.32% | 68.88% → 71.02% | +2.14 [+0.07, +4.28] | 39.97% → 52.29% |
| Flash / protected | 50.88% → 56.19% | 58.19% → 60.91% | +2.73 [+0.66, +4.94] | 30.01% → 34.96% |
| Protected / Flash | 60.10% → 67.40% | 69.25% → 71.31% | +2.06 [+0.07, +4.06] | 38.20% → 50.37% |
| Protected / protected | 52.36% → 54.28% | 59.22% → 59.14% | −0.07 [−2.14, +1.99] | 30.90% → 33.85% |

The primary protected contrast showed little change in rotation-balanced accuracy. Its original-order change was +1.92 points [−0.81, +4.72] and four-choice NLL was 1.0312 → 1.0190, with a paired difference interval of [−0.0457, +0.0212]. The rate correct in all four orders rose 2.95 points [+0.29, +5.53]. The larger original-order gains than balanced gains for both Flash inference contrasts show sensitivity to the presented option order.

With protected-trained supervision, balanced accuracy was 42.04% question-only under Flash, 59.14% with the full article under protected, and 71.31% with the full article under Flash. With protected inference, the A/B positions' average probability mass moved from 56.65% to 53.74%. With Flash-trained Flash inference it moved from 54.39% to 49.50%. These changes indicate a shift in option-position preference. They do not establish what evidence the model used.

HPG jobs 53267683, 53270971, 53273563, 53273758, 53273841, 53273974, 53273975 and 53274861 completed the twelve checkpoints. [Full metrics by length and difficulty](../../results/general_benchmarks_evidence_loss/quality-transfer-summary.json) · [Original signed score receipts](../../results/general_benchmarks_evidence_loss/quality-transfer-outcomes.json.gz)
