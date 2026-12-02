# Transfer an answer-letter correction between QuaRTz and PIQA

For each of the seven frozen Llama 3 8B Instruct readers, take the median displayed A-minus-B center from the two QuaRTz answer orders. Subtract that fixed scalar from each individual PIQA presentation's A-minus-B margin. The median does not use QuaRTz answers, PIQA scores or PIQA answers. This is a readout change on pre-existing checkpoint outputs. [Prospective protocol](PROSPECTIVE_E352.md) · [Lean proof and exact interval sweep](../letter_offset_intervals_lean/README.md)

## QuaRTz to PIQA, prespecified direction

| Criterion on 1,838 PIQA validation questions | Untouched | KAM | Dot |
| --- | ---: | ---: | ---: |
| Original scores, both orders correct | 62.24% | 60.34% | 37.58% |
| Fixed donor correction, both orders correct | 63.87% | 62.13% | 61.32% |
| Fixed donor correction, fair single-order accuracy | 78.70% | 78.02% | 77.71% |
| Unchanged two-order pooled accuracy | 84.98% | 84.64% | 84.58% |
| Best possible constant, both orders correct | 64.31% | 62.57% | 61.75% |
| Per-question midpoint from both scores, both orders correct | 84.49% | 83.59% | 82.90% |

The fixed donor offset raises dot's both-order accuracy **23.74 [21.66, 25.89] points** with improvements in all three paired seeds. It closes **21.94 [19.98, 24.00]** of the original 22.76-point KAM–dot gap. The corrected gap is **+0.82 [−0.47, +2.13]** and passes the prespecified ±5-point equivalence criterion. Both forward thresholds pass. The transfer accounts for most of the original gap under this scoring rule.

Even the evaluation-only best constant reaches just 61.75% for dot, compared with the 82.90% upper bound from allowing one correction per question. That shows why these frozen scores leave substantial error after removing a shared displayed-letter preference. The single-order estimate averages performance across the two possible presentations, with one model call for either presentation at deployment. The actual two-order pool remains about seven points stronger. No new serving latency was measured.

## Reciprocal diagnostic and exact scope

On the 384 QuaRTz development questions, the opposite transfer raises dot from **57.20% to 74.13%** correct in both orders, a **+16.93 [13.65, 20.44]** point change. KAM scores **75.43%** after correction. The corrected difference is **+1.30 [−0.70, +3.11]**. Untouched Llama falls from **75.26% to 73.70%** under the reciprocal offset. Treat this direction as descriptive.

The paired intervals keep the three fixed seed pairs and resample whole source groups. Each check uses the original exact A/B logits, displayed-A tie rule and both original option identities. For a row with distinct displayed margins, the shared offset must exceed the smaller margin and be at most the larger one. A correct pooled tie does not yield a feasible interval. The finite maximum counts, with no recipient offset released or applied, were computed from the pooled-correct intervals only. Exact arithmetic verifies all interval masks independently of the direct logits decision.

Both donor receipts and both recipient prediction receipts were sealed before the owner-only answer join. All 14 source checkpoint receipts and both publishers' baseline counts and tie totals replay exactly. Two replay runs with the final frozen reducer were byte-identical. Neither benchmark's official test or training keys were used. [Numerical aggregate](aggregate.safe.json) · [Pre-key commitments](label-free-seal.safe.json) · [PIQA source scores](../piqa_matched_development/README.md) · [QuaRTz source scores](../quartz_matched_development/README.md)
