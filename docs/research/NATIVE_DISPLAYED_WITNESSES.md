# Are native support witnesses actually visible in the reader inputs?

Replay the five frozen candidate selections for every native MuSiQue pair. Compare the complete 8K list and the four 1K policies using the original token cap and tokenizer. Match the reconstructed candidate section against the exact token buffer for each pair member. Locate the literal answer or accepted aliases in selected candidate passages, separate the annotated terminal source from other occurrences, and verify how many preceding source-specific bridge literals survive. Restrict the audit to the visible candidate section.

This audit uses labels and does not supply any selection or inference feature. Report the entire panel, with depth and incomplete terminal-retention strata, and describe how intact answer and joint accuracy vary with literal visibility. The comparison is diagnostic because the different selectors change several passages. An exact literal is observable and may serve as a shortcut, and may also require resolving other passages to identify it as correct. A paraphrase may preserve evidence that a literal check cannot detect. [Matched 1K reading](COMPACT_RETRIEVE_READ.md#matched-protected-hpg-generation) · [Frozen audit code](../../scripts/audit_kam_native_displayed_witnesses.py)

## Held-out native replay

HPG CPU job 53321505 matched all **1,160** reconstructed candidate sections to the original frozen input buffers. An initial lookup check treated the raw source bank as exactly the holdout. The successful replay verified the hash of the whole bank, selected the documented 116 unique IDs, and matched each prompt and outcome in their frozen order.

| Reader input | Intact 116 with every witness | Intact with answer alias visible | Incomplete with answer alias visible | Intact EM | Joint exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| First four, 1K | 1.72% | 16.38% | 4.31% | 2.59% | 1.44% |
| Blind BM25, 1K | 7.76% | 25.86% | 2.59% | 12.07% | 7.76% |
| Conditioned BM25, 1K | 24.14% | 34.48% | 4.31% | 11.21% | 7.76% |
| Annotated, 1K | 100.00% | 100.00% | 26.72% | 27.30% | 17.53% |
| Full 20 passages, 8K | 100.00% | 100.00% | 27.59% | 6.32% | 3.45% |

The annotated compact and full rows use the same three protected checkpoints and both show all literal witnesses in the 116 intact contexts. Compact annotated selection gained **20.98 points [14.16, 28.16]** in intact EM and **14.08 [7.96, 20.90]** in joint exact. Context length, position and distractor count change together. This comparison establishes that the earlier literal coverage difference cannot account for the score difference by itself.

Conditioned retrieval introduced all source witnesses on 20 cases that lacked them under blind BM25 and lost complete coverage on one. In the gaining subset, intact EM improved by 20.00 points [3.33, 36.67] and joint improved by 15.00 [−1.67, 31.67]. Those subgroup results use measured evidence sets and are exploratory. Across all 116 pairs the two blind selectors gave identical joint rates. [Witness availability and joined metrics](../../results/general_benchmarks_evidence_loss/native-displayed-witnesses-summary.json) · [Numeric audit receipts](../../results/general_benchmarks_evidence_loss/native-displayed-witnesses-outcomes.json.gz)

![Evidence witness availability and generated performance under the matched native reader](../../results/general_benchmarks_evidence_loss/native-displayed-witnesses.png)

[Reproduce the figure](../../scripts/plot_kam_native_witnesses.py)
