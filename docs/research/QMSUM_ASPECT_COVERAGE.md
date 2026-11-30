# Select evidence for multiple parts of a long meeting question

Use the original QMSum train-release source and reserve all 31 meetings from the first evidence budget study. Select all remaining 59 queries with two or more nonoverlapping annotated spans separated by at least two untouched turns and transcripts too long for the registered 8K budget with answer reserve. They cover 30 previously unused meetings, with original transcripts around 7.8K to 22.8K tokens. Compressed inputs keep eight in-order chunks of 256 transcript tokens, the same separators, and the entire query and conversation framing. [Original QMSum source](https://github.com/Yale-LILY/QMSum/tree/83d7768c1f2b4dfeb091385d3dc7e239b8e5bb7e/data/ALL/jsonl) · [First independent evidence budget test](QMSUM_ANNOTATED_EVIDENCE_BUDGET.md#held-out-evidence-and-summary-recovery)

Use fixed BM25 and head-tail controls. Encode the visible question and its deterministic subclauses with the existing frozen E5 encoder. Compare the top eight chunks by mean aspect affinity with greedy selection using the same aspect similarities. The greedy set score combines a per-aspect maximum with additive mean relevance. Each aspect score is normalized over the frozen candidate chunks. The maximum term has diminishing marginal gain, so another chunk that repeats an already covered aspect contributes less. The Lean statements check that property and the conditional greedy deficit contraction. Annotated intervals enter only an oracle that picks the eight highest mean fractions of gold span tokens. [Coverage proof](AspectCoverage.lean)

The primary comparison is greedy coverage against dense additive on the minimum fraction of any annotated span recovered. Require at least **5 points** improvement and a positive paired meeting-bootstrap lower bound. The same comparison must meet a **1.5-point ROUGE-L** noninferiority tolerance with the same cached untouched Flash reader. Report mean span recall, full and partial coverage across all required spans, and output ROUGE-L for every method. Measure warm-bank question encoding, scoring and prompt assembly, then add the exact selector times for each batch to its reader time as a serialized serving estimate. Exclude the one query used to warm the online selector from that estimate. Log the offline embedding build separately.

## Held-out multiple-span results

The test retained **59 questions in 30 meetings**, with 45 two-span, ten three-span and four four-span cases. Intact transcripts range from **7,830 to 22,848** prompt tokens. The fixed E5 bank indexed 1,516 unique chunks in 0.85 seconds. The p50 timings use unchanged reader batches of up to four questions. [Numeric readout and paired intervals](../../results/general_benchmarks_evidence_loss/qmsum-aspects-summary.json) · [Frozen and original numeric receipts](../../results/general_benchmarks_evidence_loss/qmsum-aspects-outcomes.json.gz) · [HPG accounting](../../results/general_benchmarks_evidence_loss/qmsum-aspects-scheduling.txt)

| 2,048-token selection | Mean span coverage ↑ | Minimum span coverage ↑ | At least one token in every span ↑ | ROUGE-L ↑ | Selector + reader first-token p50 ↓ |
|---|---:|---:|---:|---:|---:|
| Head and tail | 16.59% | 1.32% | 6.78% | 22.38 | 612.36 ms |
| BM25 | 35.71% | 16.76% | 47.46% | 24.11 | 620.26 ms |
| Frozen E5 additive | 36.93% | 17.10% | 37.29% | 24.92 | 620.62 ms |
| Frozen E5 greedy coverage | 36.82% | 16.92% | 37.29% | 25.14 | 621.04 ms |
| Author-span oracle | 92.08% | 83.32% | 93.22% | 27.44 | 610.57 ms |

Greedy coverage changed one chunk on each of **10 questions** and left the other 49 unchanged. Minimum-span coverage changed **−0.18 [−0.58, 0.00] points**, missing its primary gate. ROUGE-L changed **+0.22 [−0.27, 0.69]**, satisfying noninferiority. Against fixed BM25, greedy coverage gained **1.03 [−0.41, 2.30]** ROUGE-L and maintained similar mean minimum-span coverage. Head and tail almost always missed at least one span.

At the same budget, the annotated mean-coverage oracle improved mean minimum-span coverage by **66.41 [54.60, 77.02] points** over greedy selection. ROUGE-L rose **2.30 [0.69, 3.73]**. This leaves room for supervised evidence localization and shows how a large increase in annotated coverage can translate into a smaller change on the same summary reader. The oracle uses the authors' labels and its timing excludes their acquisition.

[Score and coverage figure](../demo/media/qmsum-span-coverage.png) · [Figure source](../../scripts/plot_kam_qmsum_span_coverage.py)
