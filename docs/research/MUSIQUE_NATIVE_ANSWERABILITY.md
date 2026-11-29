# Does evidence supervision transfer to native answerability decisions?

MuSiQue-Full supplies paired answerable and unanswerable versions of the same question. This experiment tests whether HotpotQA endpoint supervision transfers to recognizing incomplete evidence. It uses natural context pools and keeps answerability recognition separate from choosing the correct endpoint and generating an answer. [Paired endpoint results](MUSIQUE_LEXICAL_CHALLENGE.md)

Match publisher train-member pairs with the same ID and question. Keep pairs with 20 native paragraphs per version, exactly one annotated earlier support absent from the incomplete version, and the terminal document shared. Use the publisher train member as evaluation-only data for the HotpotQA and PG-19 adapters. Exclude reused question IDs or wording and prior foreground support, and test all visible source documents against the training document and title hashes. Select by maximum native document overlap and then by a fixed hash. Make no claim that the paired context pools otherwise differ by only one paragraph. Report the actual overlap by depth.

Retain the publisher's passage order. Cap each native passage at 160 tokens, and require the complete version to contain a literal answer witness in every marked support after truncation. Apply the same native per-passage cap to the incomplete version. Supplement with a deterministic list of disjoint reference passages common to each pair, excluding known answer terms of at least three characters from the supplemental source text. Keep exact 4K and 8K token counts. Balance the two-, three- and four-hop group sizes, up to 48 pairs per group and at least 16, after all preprocessing checks.

Use the same two labels in mirrored A/B order to detect whether each input contains enough evidence. Test the same three protected-trained endpoint and control seeds with Flash and protected inference. The primary metric is balanced answerability accuracy at 8K under protected inference. Report accuracy by native label, accuracy on both members of a question pair, within-question ranking, and AUROC. Count ties against hard accuracy and give them half credit in ranking. Resample question families conditional on the three fitted seeds. The publisher labels measure sufficiency in the assigned context. The experiment does not grade free-form answers.

## Frozen HPG fixture

The tokenizer audit in CPU job 53269745 retained 22 pairs at each depth, 66 pairs in 63 question families. The paired native contexts shared a median of 18, 17 and 15 documents at two, three and four hops. The four-hop overlap ranged from 6 to 17. The panel therefore supports a native-label recognition comparison across depth. Differences in the rest of the natural contexts may contribute to depth effects. [CPU source eligibility](../../results/general_benchmarks_evidence_loss/mu-native-source-eligibility.json) · [Visible-support gate](../../results/general_benchmarks_evidence_loss/mu-native-input-eligibility.json) · [Frozen manifest](../../results/general_benchmarks_evidence_loss/mu-native-answerability-manifest.json)

## Matched HPG results

| Inference | Balanced accuracy, control → endpoint CE | Paired effect, points [95% interval] | Both versions correct | Within-question ranking |
| --- | ---: | ---: | ---: | ---: |
| 4K Flash | 49.49% → 48.74% | −0.76 [−6.57, +5.03] | 20.71% → 11.11% | 54.29% → 55.56% |
| 4K protected | 50.51% → 51.26% | +0.76 [−4.36, +5.99] | 15.66% → 13.13% | 55.05% → 50.00% |
| 8K Flash | 49.49% → 47.73% | −1.77 [−4.52, +0.78] | 0.00% → 3.03% | 44.70% → 51.77% |
| 8K protected | 50.25% → 49.24% | −1.01 [−2.91, +0.77] | 2.02% → 0.00% | 42.68% → 43.94% |

At 8K under protected inference, the supervised checkpoint identified 98.48% of supported versions and 0.00% of incomplete versions, averaged over the three seeds. Its AUROC ranged from 0.437 to 0.490. The three two-, three- and four-hop balanced accuracies were 50.00%, 49.24% and 48.48%. Flash at 8K also favored the supported label, recognizing 90.40% of supported versions and 5.05% of incomplete versions after supervision. The rank metrics show little separation on this panel even when the decision threshold can vary. The HotpotQA supervision improved endpoint choice on its original task, with balanced sufficiency near chance here under both attention policies.

HPG jobs 53266052, 53267683, 53273975, 53273974 and 53273758 completed the six evaluations. [Results by depth, class and seed](../../results/general_benchmarks_evidence_loss/mu-native-answerability-summary.json) · [Original receipts](../../results/general_benchmarks_evidence_loss/mu-native-answerability-outcomes.json.gz)
