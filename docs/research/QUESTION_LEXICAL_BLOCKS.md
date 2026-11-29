# Can the question identify evidence among all eligible blocks?

Simple word overlap distinguished the two marked bridges in the question-only diagnostic. Test whether this survives the real shortlist competition. Score every eligible nonzero older 64-token block using only its visible text and the visible question. Keep five flexible slots, with the first, preceding and current blocks handled by the original policy. The ranker receives no bridge boundaries, support labels or relevance annotation. [Question score frontier](QUESTION_ROUTE_SCORE_FRONTIER.md#matched-hpg-results)

Compare fixed position, distinct-word overlap and BM25. Estimate BM25 document frequencies exclusively from the original 4K HotpotQA fitting inputs and use fixed (k_1=1.2) and (b=0.75). Compare BM25 with the other question from the same prefix to measure question dependence. Use lower block index to resolve ties. Report gold and rival hit@5 and gold hit@1 on the unchanged native MuSiQue and independent 2Wiki 8K panels. Reuse the training-range location and width interventions for diagnosis. Require at least 40% gold hit@5 and a 10-point gold-minus-rival advantage in both original 8K panels before pursuing a hybrid shortlist. Report CPU time on two questions sharing one decoded prefix. This test measures selection with visible text and uses the route replay's controlled prompt rendering.

## All-block results

HPG CPU job 53303060 fit document frequencies from 3,904 eligible training blocks. BM25 cleared both locked original-8K criteria.

| Original 8K panel | Gold hit@1 | Gold hit@5 | Rival hit@5 | Gold minus rival, points |
| --- | ---: | ---: | ---: | ---: |
| Native MuSiQue | 23.44% | 64.06% | 3.12% | +60.94 [45.83, 71.43] |
| Independent 2Wiki | 30.00% | 92.50% | 5.00% | +87.50 [75.00, 97.50] |

Replacing the question with the second question for the same prefix reversed the preference exactly. Distinct-word overlap reached 46.88% gold hit@5 on native MuSiQue and 87.50% on 2Wiki. The fixed earliest-five control scored zero hits at these bridge sites. On native MuSiQue, putting the same supports at training-range sites retained 64.06% BM25 gold hit@5 at 8K and raised it to 67.19% at 4K. The measured 8K CPU medians were 7.32 ms for native MuSiQue and 7.03 ms for 2Wiki, each including decoding the eligible blocks once and ranking two questions.

Selection is possible on this controlled input without the annotated coordinates. Test the downstream answer effect on the separate native answer-choice panel and keep the original protected route, wrong-question pins, and annotation ceiling. [All-case ranks and times](../../results/general_benchmarks_evidence_loss/question-route-lexical-blocks.json) · [Replay code](../../scripts/benchmark_kam_question_lexical_blocks.py)
