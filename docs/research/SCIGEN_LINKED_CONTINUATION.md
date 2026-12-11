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

## How much could a single direction help?

On the same 48 opened papers, try the five block-16 amplitudes −4, −2, 0, 2 and 4. Pick the best dose separately for each paper using the realized linked-token loss. This is an outcome-aware diagnostic. It measures the best result on this finite grid, with a separate comparison against the best constant dose.

| Mean reduction in linked NLL, nats per token | Protected | Flash |
| --- | ---: | ---: |
| SQUALL fact-edit axis, per-paper dose | 0.111 [0.072, 0.156] | 0.092 [0.058, 0.128] |
| Equal-norm signed permutation, per-paper dose | 0.105 [0.068, 0.151] | 0.086 [0.051, 0.128] |
| SQUALL minus permutation, per-paper dose | 0.006 [−0.024, 0.038] | 0.006 [−0.026, 0.038] |
| SQUALL axis, best constant dose | 0.000 | 0.000 |

Several axes have linked-token headroom when the true continuation can choose the dose. The control shows why hindsight improvement alone gives weak evidence for a transferable direction. The SQUALL axis selects the zero dose in every seed when a single constant must serve all papers. [Prespecified grid, per-seed results and whole-continuation comparison](SCIGEN_DIRECTIONAL_HEADROOM_RESULTS.json)
