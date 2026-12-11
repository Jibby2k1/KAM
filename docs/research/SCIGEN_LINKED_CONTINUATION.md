# Does an earlier table help predict its original description?

SciGen pairs scientific tables with their descriptions. Start with the official medium development role, remove prior QASPER and SciTabAlign papers by identifier and title, and drop paper and normalized-grid overlaps across official roles. Require an exact unique numeric match between a body cell and a later span of the unchanged description. After tokenization and same-dose matching, take 48 development articles by hash after four format canaries. The held outcomes in this pilot are from development, while the author-annotated expert roles remain sealed. [SciGen paper](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/149e9677a5989fd342ae44213df68868-Abstract-round2.html) · [Source census](SCIGEN_CONTINUATION_SOURCE.json)

Give the frozen reader the table and the original description prefix. Compare intact table, claim-only, a mask of the linked cell, and an equally long numeric/text-matched non-linked cell mask. The two masks preserve every unedited token ID and position. Use teacher-forced negative log likelihood on 119 linked tokens and 8,384 description tokens per seed. Aggregate per article and pair all three frozen endpoints. This evaluates copying of values that actually occur in the given descriptions.

| Paired contrast | Protected | Flash |
| --- | ---: | ---: |
| No table minus full table, linked | 2.419 [2.047, 2.805] | 2.504 [2.152, 2.875] |
| Linked-cell mask minus same-dose sham, linked | 2.270 [1.898, 2.664] | 2.360 [2.001, 2.742] |
| Linked-cell mask minus same-dose sham, other tokens | 0.004 [−0.003, 0.010] | 0.003 [−0.007, 0.010] |
| No table minus full table, full continuation | 0.469 [0.403, 0.541] | 0.481 [0.412, 0.556] |

Positive differences mean lower loss in the second-named condition. Units are nats per token, with 95% paper-paired intervals. Every seed has positive linked effects for both comparisons in both attention modes, clearing the prespecified pilot gates. The linked-cell effect is concentrated on the exact matched value. Both frozen readers use this lexical information and the result does not measure a gain from training. [Paired results and counts](SCIGEN_LINKED_CONTINUATION_RESULTS.json)

A separate CPU admission has sealed 384 training papers and 74 author-annotated expert papers. Those expert outputs were not used in this development comparison.
