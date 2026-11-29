# Where does question-conditioned routing lose the evidence?

The direct question objective changed native 8K hard-route preference by +0.17 points. The fit compared the two annotated bridge groups, while the implemented hard router compares every older block. Replay the three frozen seed pairs to locate the failure. [Matched training result](QUESTION_CONDITIONED_ROUTE_TRAINING.md#matched-hpg-results)

At the final tile in layers 8, 16 and 24, measure the supervised log-mean-exp contrast, the proportion of heads it ranks correctly, the best gold score relative to the fifth non-gold eligible score, and whether the actual device shortlist includes either bridge. The first, preceding and current blocks occupy three mandatory slots. Check exact flexible set agreement with the reconstructed proxy scores and replay every original MuSiQue hard-route count before interpreting the reconstruction. An untrained question-token overlap preference on the same excerpts tests whether there are inexpensive visible distinctions.

Report fitting inputs separately, including the orientation seen under each training seed and its swapped counterpart. Evaluate the frozen native MuSiQue and independent 2Wiki pairs. Move the same native excerpts to hashed positions inside the original training bands at 8K, preserving the exact token multiset and question suffix. Reduce the same near-site prompts to 4K by dropping one fixed intervening filler segment. Both layouts preserve the same candidate tokens and absolute candidate positions. Changing width this way also changes the distance to the question and the number of intervening distractors.

These are diagnostic contrasts using the original matched weights. Report paired family intervals and all three seeds for soft preference, cutoff and hard selection. A larger improvement on the fitting views alone indicates limited transfer within this comparison. Better relative preference with an unchanged or negative all-block cutoff points to competition with background blocks. Include the route score and actual hit rate at every stage, even when they disagree.

HPG CPU job 53299741 validated all four fitting orientations and both native width transforms against their frozen question suffixes and candidate token blocks. The unchanged 2Wiki frames enter the same scorer. [Evaluator](../../scripts/probe_kam_question_route_frontier.py) · [Paired summarizer](../../scripts/summarize_kam_question_route_frontier.py)

## Matched HPG results

Every archived native hard-hit count replayed exactly. The reconstructed flexible sets matched at least 99.99% of heads in every condition. On fitting orientations seen by the optimizer, the gold-versus-rival score ranked correctly in **50.23% → 50.74%** of heads, a **+0.51-point** gain [0.30, 0.71]. This score comparison is weak even for the fitting views.

| Panel | Gold vs rival correct direction, control → fit | Fitted gold score minus global cutoff | Actual gold hits, control → fit | Actual rival hits, control → fit |
| --- | ---: | ---: | ---: | ---: |
| Native MuSiQue, original 8K | 49.77% → 49.82% | −1.50 logits | 7.67% → 8.81% | 7.63% → 8.59% |
| Same MuSiQue, training-range 8K | 49.87% → 49.92% | −1.53 logits | 5.78% → 6.39% | 5.69% → 6.23% |
| Same MuSiQue, same positions at 4K | 50.05% → 50.27% | −1.11 logits | 15.29% → 16.80% | 15.22% → 16.59% |
| Independent 2Wiki, original 8K | 49.78% → 49.82% | −1.80 logits | 5.13% → 6.02% | 5.20% → 5.87% |

On original MuSiQue the fit moved the gold score toward the cutoff by +0.228 logits [0.212, 0.244]. Gold and rival both gained absolute hits, so their difference changed by only +0.17 points. At the same nearer sites, shortening the context increased both absolute hit rates while the supervised question discrimination remained near chance. Word overlap distinguished the two annotated excerpts with 97.66% accuracy on MuSiQue and 100% on 2Wiki. That lexical score compares the two named excerpts in this controlled rendering. The device router also competes against all eligible background blocks. The measurements point to weak question conditioning at the score level as well as a below-cutoff gold score.

[Paired score, hit and cutoff estimates](../../results/general_benchmarks_evidence_loss/question-route-frontier-summary.json) · [Exact numeric receipts](../../results/general_benchmarks_evidence_loss/question-route-frontier-outcomes.json.gz) · [Input audit](../../results/general_benchmarks_evidence_loss/question-route-frontier-input-audit.json)
