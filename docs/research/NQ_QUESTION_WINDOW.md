# Which prompt rows need dense attention?

With a 24-token cap, the 32-query policy assigns dense attention to the last eight prompt query rows. The matched evidence-anchor experiment found no benefit from denser attention at known witnesses. Its 96-query tail had an uncertain positive F1 estimate. This study isolates the earlier question positions without changing any input token. [Original-order anchor result](NQ_POSITION_ANCHORS.md#hipergator-result)

Freeze all 64 pairs above 2K tokens from the native Natural Questions test. Each pair has a supported question and a native unanswerable question on separate articles matched within 32 model tokens. This panel is independent of the anchor cohort and was previously evaluated for native abstention. Reuse its original token and question digests.

Compare the ordinary 32-query tail and the 96-query tail with two readers that add the same number of dense rows outside the ordinary tail. The question window adds the remaining prompt query rows after the article until the start of the ordinary tail. The body window adds the immediately preceding span of the same size inside the article. Both execute the same number of sparse and Flash dispatches, and both preserve causality. The frozen panel needs **8–25** extra dense rows per request.

A dense window of width $w$ shifted $w$ tokens later adds exactly $w^2$ allowed query-key pairs per head and layer. The question arm performs 7,340,892 such pairs across the added windows, compared with 7,325,334 for the body arm, a **0.21%** difference in their added work. The common 32-query tail is extra to both. Measure latency directly, and use separately cropped SDPA to check the added output rows and bitwise equality outside them. [Exact causal-pair calculation](ResponseTailWindow.lean)

The primary gate requires a five-point supported F1 improvement over the adjacent body windows and a paired article-bootstrap lower bound above zero. The native guardrail compares with ordinary tail 32 and requires a point estimate of no more than two points lost and a lower bound no worse than a five-point loss. Report F1, EM, both abstention rates, prefill and generation latency, and peak allocated bytes on all four readers. Fix the three checkpoint hashes and the author grader. [HPG runner](../../scripts/eval_kam_nq_question_window.py)

## HiPerGator results

Complete question coverage gained **1.81 F1 points [−2.64, 6.82]** over the adjacent body control, missing the primary gate. Relative to tail 32 it gained **3.03 F1 points [−1.41, 8.09]** and **3.13 native abstention points [−1.04, 7.81]**. The native guardrail passed. Tail 96 scored similarly to the question window. Generation time includes effects of the generated length, so the first-decision comparison better isolates added attention work. [Paired results](../../results/general_benchmarks_evidence_loss/nq-question-window-summary.json) · [Original GPU receipts](../../results/general_benchmarks_evidence_loss/nq-question-window-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/question-and-shape-hpg-accounting.txt)

| Reader | Supported F1 | Supported EM | Native abstention | Supported false abstention | First decision p50 | Complete p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tail 32 | 67.23 | 60.94% | 62.50% | 12.50% | 1.119 s | 6.56 / 32.53 s |
| Extra body rows | 68.45 | 61.46% | 63.02% | 10.94% | 1.126 s | 6.66 / 34.68 s |
| Extra question rows | 70.26 | 63.02% | 65.63% | 11.98% | 1.128 s | 6.33 / 34.67 s |
| Tail 96 | 70.24 | 62.50% | 66.15% | 11.98% | 1.120 s | 6.18 / 34.44 s |

The reader's added rows passed the cropped SDPA and padding invariance checks. The paired question-minus-body interval remains compatible with both a small loss and a useful gain. Keep tail 96 as a cost reference and use a new corpus or article set before optimizing a question-specific selector.
