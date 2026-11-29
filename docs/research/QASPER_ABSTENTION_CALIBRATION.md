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
