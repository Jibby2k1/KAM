# Does the answerability signal survive a higher-precision readout?

The matched native sufficiency fit produced many small mirrored margins and exact BF16 ties. Hold the checkpoint, BF16 backbone, attention policy, prompt bytes and final hidden states fixed. Compute separate BF16 and FP32 output logits, and a factored FP64 dot product between the hidden state and the difference of the two frozen output rows. The FP64 path removes separate-logit cancellation at the output while keeping the hidden representation fixed. [Native sufficiency fit](NATIVE_SUFFICIENCY_TRAINING.md#matched-hpg-results)

Require exact replay of every archived BF16 margin on the 116 native pairs at both widths before interpreting precision differences. Evaluate the same checkpoints on the previously frozen, disjoint 60-pair one-support deletion panel at compact 1K, early 8K and late 8K. Preserve the two possible answer orders. Include all three seeds and both inference policies. [Exact support deletion panel](MUSIQUE_SUPPORT_DELETION.md)

Report tie frequency, strict and fair-random-tie accuracy, AUROC, and within-question complete-versus-incomplete rank. Measure FP64 minus BF16 on the 8K protected sufficiency checkpoints first. A recovery of at least five strict accuracy points and a paired lower 95% bound above zero establishes a practical change from the output arithmetic on this panel. Report whether the resulting complete-context discrimination improves over the matched control using the same FP64 arithmetic. On the exact-delete panel, compare the 8K late rank against chance and its matched control. Use a 60% rank target with a paired lower bound above 50% and at least two positive seeds. A tie reduction can improve strict accuracy without improving evidence ranking.

## Matched HPG results

All archived native BF16 margins replayed exactly. The unchanged 8K protected sufficiency checkpoints rose from **39.37% to 53.45% strict balanced accuracy** when only the output arithmetic changed. The paired increase was **14.08 points [11.65, 16.53]** and ties fell from 172 to zero of 696 decisions. Fair-random-tie accuracy improved 1.72 points [−0.21, 3.65]. At 4K, the strict score rose from 32.04% to 49.57%. Separate FP32 and factored FP64 agreed on aggregate strict and rank decisions in every cell.

| Question pairs and layout | Reader | FP64 control rank | FP64 sufficiency rank |
| --- | --- | ---: | ---: |
| 116 native pairs, 8K | Protected | 50.86% | 53.74% |
| 60 exact deletions, compact 1K | Protected | 64.44% | 66.11% |
| 60 exact deletions, early 8K | Protected | 51.67% | 51.11% |
| 60 exact deletions, late 8K | Protected | 53.33% | 51.11% |
| 60 exact deletions, late 8K | Flash | 49.44% | 59.44% |

The output-precision recovery gate passed. At 8K on the native panel, the FP64 within-question rank difference remained uncertain at +2.87 points [−3.83, 9.48]. The late exact-deletion gate failed. Protected rank was +1.11 points [−8.05, 10.11] versus chance and −2.22 [−10.93, 6.67] versus its control. The secondary Flash result fell below the registered 60% target.

A separately fitted lexical control used 54 disjoint exact replacements and the identical 60 test pairs. It consumed the question and visible candidate paragraphs. The confirmed decoded candidate sections were identical across context layouts. Structural features alone ranked **48.33%** of pairs, and adding question–paragraph lexical match reached **68.33%** [56.14, 79.37]. On the 36 test pairs without a duplicate literal witness it reached **75.00%** [61.11, 88.24]. It achieved 60.00% strict balanced accuracy and rejected 85.00% of incomplete contexts. This gives an inexpensive ranking reference on the exact edit fixture.

## Reproduce

[Precision evaluator](../../scripts/eval_kam_sufficiency_readout_precision.py) · [Summarizer](../../scripts/summarize_kam_sufficiency_readout_precision.py) · [Summary](../../results/general_benchmarks_evidence_loss/sufficiency-readout-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/sufficiency-readout-outcomes.json.gz) · [Exact lexical implementation](../../scripts/benchmark_kam_exact_sufficiency_lexical.py) · [Lexical scores and hashes](../../results/general_benchmarks_evidence_loss/exact-sufficiency-lexical.json)
