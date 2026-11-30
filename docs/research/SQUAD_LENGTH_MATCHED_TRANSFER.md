# Length-matched answerability transfer on SQuAD 2.0

Prompt length alone ranked the fresh QASPER native cohort unusually well because earlier studies had used nearly all the remaining untruncated native papers. This follow-up fixes a single paragraph and exact prompt length across one supported question and one publisher-marked unanswerable question. It tests whether frozen scores still distinguish answerability under that control. SQuAD provides independently written unanswerable questions on existing paragraphs. [QASPER diagnostic](QASPER_EVIDENCE_SUFFICIENCY.md#fresh-test-results-on-hipergator) · [Publisher data and evaluator](https://rajpurkar.github.io/SQuAD-explorer/)

## Fixed transfer slice

The publisher development release has 220 paragraphs across 34 articles with both labels, an identical token count, and inputs compatible with the ragged reader. Freeze 80 pairs by a deterministic hash order that gives each article a turn. The final slice has 160 questions across all 34 eligible articles, with prompt lengths from 258 to 767 tokens. Its known adaptation titles and question surfaces and the publisher training titles were excluded. For supported cases, verify that every answer annotation matches its exact span in the paragraph. The publisher training census found 1,375 additional matching contexts across 250 eligible articles. No SQuAD examples are used to fit or calibrate these scores. [Exact pair IDs and digests](../../results/general_benchmarks_evidence_loss/squad-length-matched-transfer-manifest.json) · [Builder](../../scripts/audit_kam_squad_answerability.py)

Use the same frozen Llama readers and the 32-query Flash window. Compare the original abstention margin, joint probe, paired-only probe, and blend on the same forward pass. Count the fraction of pairs ranking the unanswerable question higher, with half credit for ties. Report equal-weight article means and paired article-bootstrap intervals. Lean checks that any deterministic score that sees only the shared context and token count ties every pair and gives exactly one half under any normalized weighting. Also score ordinary generations and replay the QASPER-fixed thresholds with the publisher's answer F1 and exact match. Report exact emitted abstention separately. This short-context slice tests the length confound directly and checks transfer across domains. [GPU runner](../../scripts/eval_kam_squad_answerability_transfer.py)

[Geometry-only chance result in Lean](SufficiencyProbe.lean)

## HiPerGator results

| Frozen score | Equal-weight article ranking | 95% article interval |
| --- | ---: | ---: |
| Original first-token margin | 89.79% | 84.23–94.77% |
| Joint evidence probe | 71.73% | 62.41–80.72% |
| Paired-only evidence probe | 75.65% | 67.65–83.50% |
| Margin–probe blend | 88.24% | 82.03–93.79% |
| Context and length alone | 50.00% | exact |

The paired-only probe lagged the original margin by **14.13 article-weighted points [−21.57, −6.37]**. The blend difference was **−1.55 points [−3.92, +0.74]**. The same-paragraph geometry removes length and article identity as explanations for score direction. The questions differ inside each pair, so this experiment measures answerability ranking across questions. The QASPER intervention compares edited evidence for the same question. [Per-seed and paired article analysis](../../results/general_benchmarks_evidence_loss/squad-length-matched-transfer-summary.json)

| Answer policy | Supported F1 | Supported EM | Native abstention | Supported false abstention |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 32-query Flash | 83.60 | 70.42% | 49.58% | 2.50% |
| QASPER shared margin lock | 83.18 | 70.00% | 53.33% | 2.92% |
| QASPER blend lock | 82.09 | 69.17% | 54.17% | 4.58% |

On the equal-weight article estimand, the shared margin gained **3.76 native points [1.31, 6.70]** at **0.33 F1 points** of cost. The blend gained **4.90 native points [1.47, 8.82]** at **1.61 F1 points** of cost. The paired-only lock made no overrides. These zero-shot results apply to the fixed same-length slice of public development articles. [Raw numeric receipts](../../results/general_benchmarks_evidence_loss/squad-length-matched-transfer-outcomes.json.gz) · [Non-Bala Slurm receipts](../../results/general_benchmarks_evidence_loss/squad-length-matched-transfer-scheduling.json)
