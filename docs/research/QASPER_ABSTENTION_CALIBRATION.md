# Calibrating abstention for the 32-query Flash window

The 32-query window recovered supported answer F1 on native QASPER and reduced exact abstention on genuinely unanswerable articles. The new experiment keeps the weights, article prompt, response window, and greedy answer decoder fixed. It asks whether one first-token threshold can recover native rejections while preserving supported answer F1. [Prior QASPER quality and latency](QASPER_OPEN_ANSWER_WINDOW.md#completed-matched-hpg-results)

## Frozen papers and rule

| Panel | Source | Supported single paragraph | Supported multiple paragraphs | Native unanswerable | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| Calibration | Previously unused official development papers | 61 | 61 | 38 | 160 |
| Confirmatory test | Previously unused official training-release papers | 63 | 63 | 34 | 160 |

Use all remaining eligible unanswerable papers at the 8K limit. Select one question per paper and rank sources and questions by fixed hashes. Exclude every paper from the 384-paper run and its eight-paper pilot. Reserve the entire publisher test split used in earlier KAM retrieval studies. The audit rejects shared normalized titles and question surfaces, checks the recorded training exclusions, and pins the source, rendered prompts and tokenizer. The test and calibration panels share zero paper IDs, question IDs, normalized question hashes or prompt hashes. Each input contains the full source article. [Frozen manifest](../../results/general_benchmarks_evidence_loss/qasper-abstention-manifest.json) · [Preparation code](../../scripts/prepare_kam_qasper_abstention.py)

For each first-token vocabulary vector, compute the logit for the first token of `INSUFFICIENT` minus the largest logit for any other token. An override delivers the exact canonical abstention when this margin meets or exceeds the threshold. Otherwise return the original greedy answer. Original exact abstentions are preserved either way. The same first forward pass supplies the margin and the original decode, so the calibrated output can be replayed exactly from the margin and the actual GPU-generated answer. The pinned publisher grader assigns the canonical abstention F1 zero on every supported example and one on every native unanswerable example. [Matched HPG runner](../../scripts/eval_kam_qasper_abstention.py)

Sweep the distinct margins on the development papers and include the policy with no override. Select one threshold shared across the three seeds. Maximize the number of new correct native abstentions subject to at most one point of mean supported F1 loss and at most two points in any seed. Break ties by lower mean F1 loss, fewer new supported abstentions, then a higher threshold. Hash the exact development receipts and publish the choice before running any test job. [Threshold selection and replay](../../scripts/summarize_kam_qasper_abstention.py)

## Confirmatory decision

Compare the frozen 32-query threshold with the same window's ordinary decode, protected attention, and full Flash on the same 160 fresh papers and three checkpoints. Report publisher F1 on supported papers, exact native abstention, false abstention on supported papers, and normalized exact match. Keep both evidence-depth strata. Batches of four share all input tokens, a 24-token cap, and the same RTX PRO 6000 precision and runtime. Each shard audits first-token logits under a causal future-token mutation.

Require at least five points of new native abstention versus uncalibrated 32 queries, a paired paper-bootstrap lower 95% bound above zero, and at least two seeds with positive gains. The paired supported F1 lower bound must be at least −2 points. Report actual F1 change and interval independently, including any point loss. The test also reports a retrospective sweep under zero-, one- and two-point mean F1 loss caps as a diagnostic for this one margin. The retrospective calculation happens after the frozen evaluation and leaves the threshold unchanged.

## Development-locked threshold

The 24 disjoint development jobs produced 480 matched seed-paper outcomes. The sweep evaluated 215 choices and selected **−0.1875 logits**. It recovered two correct abstentions among 114 native seed-paper outcomes, taking exact abstention from **69.30% to 71.05%**. Supported answer F1 was **37.01 → 36.18**, a loss of 0.83 points. The policy added ten false abstentions among the 366 supported outcomes. This choice and the signed development receipts were published before releasing the test jobs. [Locked cutoff and development sweep](../../results/general_benchmarks_evidence_loss/qasper-abstention-choice.json) · [28 development and checkpoint receipts](../../results/general_benchmarks_evidence_loss/qasper-abstention-dev-outcomes.json.gz)

## Fresh-paper results

Each row uses the same 160 papers and three frozen seeds. Supported F1, EM and false abstention use 126 supported papers. Correct native abstention uses the other 34 papers. [Paired scores and decision](../../results/general_benchmarks_evidence_loss/qasper-abstention-summary.json) · [53 signed numeric receipts](../../results/general_benchmarks_evidence_loss/qasper-abstention-outcomes.json.gz)

| Reader | Supported answer F1 | Supported exact match | Correct native abstention | Supported false abstention |
| --- | ---: | ---: | ---: | ---: |
| Protected | 18.14 | 5.82% | 63.73% | 41.53% |
| 32-query Flash | 29.23 | 8.20% | 58.82% | 22.22% |
| 32-query Flash with locked cutoff | 28.46 | 7.94% | 60.78% | 25.93% |
| Full Flash | 30.92 | 8.47% | 50.00% | 18.52% |

The locked cutoff recovered **two correct abstentions in 102 native seed-paper outcomes**, both in one seed. Correct abstention rose **1.96 points [0.00, 4.90]** and missed the prespecified recovery criteria. Supported F1 fell **0.77 points [−1.47, −0.28]**. It cleared the two-point noninferiority margin and incurred a measurable F1 loss. The cutoff also added **14 false abstentions in 378 supported seed-paper outcomes**. The paired intervals resample papers within the frozen strata conditional on the checkpoints.

Calibrated 32-query Flash exceeded protected by **10.32 F1 points [7.19, 13.60]** with **2.94 points lower native abstention [−12.75, 6.86]** when expressed as calibrated minus protected. Compared with full Flash, calibrated 32 queries achieved **10.78 points more native abstention [2.94, 19.61]** and **2.46 points lower F1 [−5.19, 0.37]**. The calibrated reader's F1 loss versus uncalibrated 32 queries was **1.03 points [0.20, 2.33]** for single-paragraph questions and **0.51 [0.10, 1.06]** for multi-paragraph questions, expressed as loss magnitudes.

The retrospective sweep over every possible shared cutoff recovered zero extra native abstentions at zero supported F1 loss, at most two within one point, and at most four within two points. Four recoveries equal **3.92 points**, below the five-point target even with test labels available for this diagnostic. These bounds apply to the recorded first-token margin and the add-only override. [Exact retrospective sweep](../../results/general_benchmarks_evidence_loss/qasper-abstention-summary.json)

![Development and fresh-paper first-token threshold trade-offs, with the frozen operating point marked](../../results/general_benchmarks_evidence_loss/qasper-abstention-tradeoff.png)

All 48 HPG jobs completed on RTX PRO 6000 GPUs. Across the first batch of every shard, future-token mutations preserved all **49,250,304** checked first-token logits. Historical Slurm records put peak shared Bala use at two during calibration. The fresh-paper jobs ran on UF-DSI after the pending queue transfers. [Allocation and queue receipts](../../results/general_benchmarks_evidence_loss/qasper-abstention-scheduling.json)

A follow-up used these receipts to certify the exact deterministic cost at the five-point target, derive the expected trade-off for randomized thresholds, and replay separate thresholds fitted on development. [Mathematical follow-up and numerical certificate](QASPER_ABSTENTION_FRONTIER.md)
