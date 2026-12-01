# Select a different 8K source budget on LongBench v2

The fixed 8K head-and-tail reader retained a median 8.12% of source tokens. Adding those excerpts changed KAM's question-only accuracy by −0.13 points. A full native context would exceed the shared Llama 3 width on every question. Test whether a question-conditioned passage budget makes the retained context more useful at the same number of input tokens. [Frozen head-and-tail results](LONGBENCH_V2_MATCHED.md#complete-fixed-budget-results)

Use all 503 pinned questions, the same original context texts, unchanged model weights, and the same four order rotations. Split each tokenized source into nonoverlapping 256-token chunks. Rank chunks by document-local BM25 on case-folded word terms from the question. Apply the fixed stopword rule, length normalization 0.75 and saturation 1.2. Break exact ties by source position. Keep the chosen chunks in their original source order, insert a separator between passages, and trim only the final selected portions needed to meet the original input budget. Every option presentation has exactly the same token count as its matched head-and-tail prompt. The selector uses no choice texts, labels, or gold spans.

Use the original HPG scoring engine, tokenizer, and RTX device type. Repeat the question-only condition with identical tokens to detect changes across the two runs. Require at least 99.5% question-only pooled decision agreement and maximum absolute aligned logit movement no greater than 0.15 in each checkpoint as a replay check. Report the passage-selected minus head-and-tail change in accuracy, gold NLL, the relative extent of source replacement and the six domain strata. A practical context-selection gain requires **+4 points** with a paired source-bootstrap lower bound above zero for KAM and dot separately. Report the untouched result and the KAM–dot comparison descriptively. This is a fixed follow-up on the same published questions.

## Equal-width held-out comparison

All question-only logits reproduced exactly on the 503 questions and seven models. The passage retrieval change retained **12.93%** median overlap with the previous head-and-tail input and had an eligible term match on **501** questions. Width and four answer presentations remained fixed.

| Frozen reader | Head and tail | BM25 passages | Paired change [95%], points |
|---|---:|---:|---:|
| Untouched Llama | 32.21% | 32.01% | −0.20 [−4.19, +3.85] |
| Fixed KAM | 30.35% | 31.94% | +1.59 [−2.24, +5.42] |
| Matched dot | 30.75% | 31.94% | +1.19 [−2.47, +4.83] |

The score changes missed the 4-point gate. The direct KAM-minus-dot difference with lexical passages was **0.00 [−1.92, +2.01] points**. Both variants had the same pooled accuracy. The answer distributions and item-level changes differed. Six-domain strata remain descriptive, since the questions are shared and subgroup sizes vary. [Source-paired summary and replay](../../results/general_benchmarks_evidence_loss/longbench-v2-passages-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/longbench-v2-passages-scheduling.txt)
