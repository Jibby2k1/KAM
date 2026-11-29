# Can the reader recognize a single missing support?

The native MuSiQue-Full pairs showed near-chance answerability at 4K and 8K. Their native distractors can differ across the two labels. This follow-up reuses those questions as a diagnostic and isolates one passage change. [Native answerability result](MUSIQUE_NATIVE_ANSWERABILITY.md#matched-hpg-results)

Keep the annotated support excerpts from the complete native context, in their original order within that context. Replace the one earlier support absent in the publisher's incomplete version with a native distractor. Match the replaced token span exactly. Select a distractor by question-word overlap and a deterministic ID tie-break, excluding distractors containing the removed answer witness. Preserve all other token IDs within each same-order pair. Record any removed witness still mentioned in the retained supports. The incomplete label describes removal of a publisher-annotated support. Other evidence could still allow a correct answer.

Compare three layouts using the same complete and incomplete candidate excerpts. Put the candidates near the final choice in a 1K context and early or late in an 8K context. The early and late 8K presentations share an exact token multiset. Use the same disjoint reference passages as the parent fixture for padding with other text. Retain the already selected questions and balance depths after the CPU gate, requiring at least 16 pairs per depth. Check both label orders against the exact token-change interval. This experiment uses audited support locations and reuses the parent evaluation set. Its outcome measures evidence recognition under the specified intervention.

Score the same six protected-trained checkpoints under Flash and protected inference. The primary diagnostic is within-question ranking for 8K late protected inference with endpoint supervision. Consider discrimination present if the mean reaches at least 60%, its family-paired 95% interval against 50% is above zero, and at least two seeds score above 50%. Report both versions correct, balanced accuracy, AUROC and per-label accuracy as well. Compare late against early in 8K using identical question/seed pairs. Report the 1K condition as a diagnostic for behavior at short context. The four-way comparison of fit and attention policy is descriptive beyond the stated primary check.

HPG CPU job 53278397 admitted 20 two-hop, 22 three-hop and 22 four-hop pairs. The frozen balanced panel contains 60 pairs in 57 families. Twenty-four retained a literal mention of the removed witness in another annotated support. The aligned replacement starts at tokens 42–487 in the early 8K layout and 7,546–8,128 in the late layout. [Input eligibility and exact-span audit](../../results/general_benchmarks_evidence_loss/mu-support-deletion-eligibility.json) · [Frozen manifest](../../results/general_benchmarks_evidence_loss/mu-support-deletion-manifest.json)

## Matched HPG results

| Fit objective and inference | Compact 1K paired rank | Early 8K paired rank | Late 8K paired rank | Late 8K balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Control, Flash | 64.17% | 57.22% | 51.94% | 50.00% |
| Endpoint CE, Flash | 65.56% | 60.28% | 51.11% | 49.44% |
| Control, protected | 72.22% | 50.28% | 58.61% | 51.39% |
| Endpoint CE, protected | 69.72% | 51.94% | 54.44% | 50.56% |

The locked 8K late protected contrast failed. The supervised model ranked the complete context above the incomplete version 54.44% of the time, or +4.44 points relative to 50% [−4.50, +13.33]. Moving the candidate supports from early to late in the same 8K token multiset changed its paired ranking by +2.50 points [−8.19, +12.90]. The matched compact condition reached 69.72% [+10.92, +27.97 points versus 50%]. At 8K late, the same protected weights identified 99.44% of complete versions and 1.67% of the edited versions. At 1K those rates were 59.44% and 50.00%.

Replacing one marked support while holding all other tokens fixed preserved a within-question ranking signal in compact contexts. Putting the same candidates near the final choice in 8K did not recover it. The complete and edited conditions remain a support-removal diagnostic, including the recorded residual witness cases. HPG jobs 53267210, 53273563, 53273758, 53273974, 53278526 and 53281110 completed all six checkpoints. [Paired estimates by depth and fit](../../results/general_benchmarks_evidence_loss/mu-support-deletion-summary.json) · [Original receipts](../../results/general_benchmarks_evidence_loss/mu-support-deletion-outcomes.json.gz)
