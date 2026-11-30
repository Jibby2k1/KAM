# Can a frozen Natural Questions locator help on scientific papers?

The 512-token BM25 relocation improved supported F1 on the original 48-article Natural Questions panel and missed both gates on the separate 64-pair native replication. Test the same lexical selection across domains on the earlier locked 384-paper open-answer QASPER panel. The papers are separate from the Wikipedia data used to choose the locator and fit its IDF. The panel has 128 supported single-paragraph, 128 supported multi-paragraph, and 128 native-null questions. [Natural Questions results](NQ_LEXICAL_LOCALIZATION.md#replication-with-native-unanswerable-questions) · [Scientific panel](QASPER_OPEN_ANSWER_WINDOW.md)

Keep the title area, question tail and exact token multiset. Compare the original layout with 32-query Flash, moving the single best 512-token body slice, moving a deterministic uniform same-size slice, and full Flash on the original. Use the unmodified Natural Questions calibration IDF, lexical and tie rules. Use the publisher grader and the same three frozen checkpoints across all inputs. Each arm uses verified cached retry to reduce repeated prefill work and measures full completion time. The BM25 arm includes route computation and token relocation.

Independently compare complete outputs and first logits with repeated uncached decoding on eight frozen batches spanning the length distribution, per arm and checkpoint. That is 384 audited outputs across policies. Report exactness, peak allocation, retrieval hit among supported papers, F1, EM and native abstention. The primary gain requires five supported F1 points over original tail 32 and a positive paired lower confidence bound. The native guardrail requires a mean loss no greater than two points and a lower confidence bound no worse than five points. Keep single-paragraph and multi-paragraph metrics visible. [Locked manifest](../../results/general_benchmarks_evidence_loss/qasper-layout-manifest.json) · [Runner and fidelity audit](../../scripts/eval_kam_qasper_blind_layout.py)

## HiPerGator results

The unchanged locator missed its supported F1 gate. The BM25 move reduced F1 by **8.03 points [5.96, 10.20]** relative to the same reader on the original text. Native abstention increased **7.03 points [1.82, 12.50]**. The uniform move also reduced F1, by **6.19 points [4.21, 8.18]**. The paired BM25-minus-uniform difference was **−1.84 points [−4.16, 0.43]**. The benchmark scored 1,152 presentations per arm across three checkpoints, with 256 distinct supported papers and 128 native-null papers. [Paired results and calibration guards](../../results/general_benchmarks_evidence_loss/qasper-layout-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/qasper-layout-outcomes.json.gz)

| Reader and layout | Supported F1 | Single-paragraph F1 | Multi-paragraph F1 | Native abstention | First logits p50 | Completion p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original tail 32 | 28.54 | 32.29 | 24.79 | 60.94% | 1.016 s | 2.41 / 3.72 s |
| BM25 move, tail 32 | 20.50 | 22.90 | 18.10 | 67.97% | 1.030 s | 2.35 / 4.41 s |
| Uniform move, tail 32 | 22.34 | 25.38 | 19.31 | 67.45% | 1.016 s | 2.32 / 3.81 s |
| Original full Flash | 29.47 | 31.99 | 26.94 | 61.46% | 1.071 s | 2.53 / 4.67 s |

The BM25 locator found a literal accepted answer string in **18.36%** of supported papers versus **6.64%** for uniform selection. It raised false abstention on supported questions from **24.22% to 40.23%**. Among the 768 supported presentations, **144** changed from an answer to abstention, costing **6.25 points** of overall F1. There were **21** changes the other way, gaining **0.62** points. The 438 presentations that answered in both layouts contributed another **−2.41** points. The contributions use the full supported denominator. [Paired error decomposition](../../results/general_benchmarks_evidence_loss/qasper-layout-error-decomposition.json) · [Reproduction](../../scripts/analyze_kam_qasper_layout_errors.py)

All **384** returned token sequences and first logits in the independently selected uncached fidelity audit matched their own layout's exact reference. In the full cache runs, uncached suffix repair was needed after the second proposal in 4 of 288 BM25 batches, 2 original tail-32 batches, 2 uniform batches and 5 full-Flash batches. The earlier positive Natural Questions estimate failed in this domain. Isolate the effect of placing selected text near the question while preserving the original article order.

## Preserve original token order

Select 96 papers from each of the three original cohorts by hash among those that fit the 514 extra tokens and the response allowance. Compare the original tail-32 reader with three inserts. Copy the selected 512-token span to the end of the article, copy the same span near the start, or copy a uniformly selected span to the end. Use two identical separator tokens on all inserts. Removing the insert must reproduce the exact original token sequence. This is an intervention on 288 reused articles with fixed annotations.

The primary test requires a five-point gain over uniform copying with a positive paired lower bound. Guard both original supported F1 and original native abstention at two points of mean loss and five points at the lower confidence bound. Measure cache-inclusive time and peak memory for all arms, including selection and copy costs. Compare cached and uncached outputs independently on six frozen batches for each checkpoint and arm. [Committed cases](../../results/general_benchmarks_evidence_loss/qasper-copy-manifest.json) · [Order-preserving reader](../../scripts/eval_kam_qasper_order_preserving_copy.py)

### Results with the original order preserved

| Layout | Supported F1 | Supported exact match | Native abstention | First decision p50 | Batch completion p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original tail 32 | 27.50 | 3.82% | 62.50% | 0.967 s | 2.34 / 3.51 s |
| BM25 copy at end | 25.97 | 3.99% | 59.03% | 1.115 s | 2.60 / 4.45 s |
| Uniform copy at end | 25.23 | 3.65% | 61.81% | 1.102 s | 2.59 / 3.76 s |
| Same BM25 copy near start | 26.16 | 3.30% | 61.46% | 1.112 s | 2.61 / 4.24 s |

The matched tail copy gained **0.74 F1 points [−1.13, 2.60]** over a uniform copy, missing the five-point target. It lost **1.54 F1 points [−3.34, 0.25]** and **3.47 native points [−8.33, 1.04]** versus the original article. The native guardrail failed. Moving the copied span from the start to the end changed F1 by **−0.19 points [−2.04, 1.67]**. The audited cache reproduced all **288** visible outputs and first logits across the four policies. [Complete intervals and serving results](../../results/general_benchmarks_evidence_loss/qasper-copy-summary.json) · [GPU outcomes](../../results/general_benchmarks_evidence_loss/qasper-copy-outcomes.json.gz) · [Slurm records](../../results/general_benchmarks_evidence_loss/qasper-copy-scheduling.txt)

![Paired changes in supported F1 and native abstention for moved and copied text on the same papers](../../results/general_benchmarks_evidence_loss/qasper-copy-move.png)

The exploratory replay restricted the earlier move experiment to the same 288 papers. All original-layout F1, exact-match and abstention grades agreed between runs. The BM25 move lost **8.42 F1 points** on these papers. Copying had a **6.88-point [4.60, 9.28]** better F1 effect than moving, alongside **9.38 points [4.51, 14.58]** lower native abstention. Copying retains the original order and adds a duplicate span, while moving retains the original length. The comparison measures the combined effects of those choices. Keep the original layout as the reader reference. [Exact paper-pair replay](../../results/general_benchmarks_evidence_loss/qasper-copy-move-replay.json) · [Replay implementation](../../scripts/analyze_kam_qasper_copy_move.py)
