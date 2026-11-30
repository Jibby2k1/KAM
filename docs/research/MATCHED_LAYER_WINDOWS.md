# Where should the dense query budget go?

On the frozen evidence edits, swapping the last eight prompt states after layer 16 transported almost all of the Natural Questions first-token evidence effect and part of the QASPER effect. A state exchange establishes what the frozen reader can use at that boundary. A separate allocation test measures whether changing the attention budget helps produce those states. [Measured state exchange](EVIDENCE_STATE_SWAPS.md)

Use the same 44 QASPER and 56 Natural Questions paired edits and three Llama checkpoints for a follow-up mechanism test. For each policy, keep the protected shortlist, query locations, and prompt tensor fixed. Give the final 16 queries full attention in exactly 16 layers. Compare four equal-work allocations.

| Allocation | Dense layers |
| --- | --- |
| Early | 1–16 |
| Middle | 9–24 |
| Late | 17–32 |
| Alternating | 1, 3, …, 31 |

The original-layout references are protected throughout, dense on the final eight prompt queries in all layers, and full Flash. At a prompt length of $N$, each band uses $256N-1920$ visible dense query-key pairs per head. The eight-query reference uses $256N-896$, with 1,024 more pairs. Capture actual prompt queries without the reserved generation suffix and compare the first-batch vocabulary logits against the established padded tail-32 execution. [Exact work count](ResponseTailWindow.lean)

The primary contrast is middle minus alternating for correct evidence-edit ordering from the original abstention-token margin. Report the held-out document intervals conditional on checkpoint weights and label this comparison a follow-up diagnostic on reused papers. Advance a policy to fresh native generation if the primary gain reaches five points with a positive lower paired bound in each corpus. Report the wide probe and the other allocation comparisons separately. Include packed-plan creation and synchronized GPU forward time in the first-decision latency. Generated answer F1 and native abstention require separate evaluation. [Runner](../../scripts/eval_kam_matched_layer_windows.py)

## Matched HPG results

| Dense allocation | QASPER original-margin ordering | Natural Questions original-margin ordering | QASPER p50 prefill | Natural Questions p50 prefill |
| --- | ---: | ---: | ---: | ---: |
| Protected | 60.61% | 58.33% | 1,112 ms | 884 ms |
| Early | 72.35% | 74.70% | 1,113 ms | 871 ms |
| Middle | 70.08% | 66.96% | 1,114 ms | 872 ms |
| Late | 65.91% | 64.58% | 1,115 ms | 872 ms |
| Alternating | 69.32% | 62.80% | 1,114 ms | 872 ms |
| Last eight in all layers | 70.08% | 66.96% | 1,116 ms | 895 ms |
| Full Flash | 71.21% | 71.13% | 1,186 ms | 915 ms |

Middle versus alternating changed original-margin ordering by **+0.76 points [−9.85, 11.74]** for QASPER and **+4.17 [−7.74, 16.07]** for Natural Questions. The wide readout changed by **+5.30 [−5.30, 15.91]** and **+7.14 [−4.76, 19.05]**. Both primary gates missed. The early band's higher Natural Questions point estimate is a secondary contrast on these reused cases. State transport and the best allocation of new dense reads measure different interventions.

The active last-eight shape reproduced all **6,156,288** compared vocabulary logits in the padded reference across the six shards. Peak allocated memory above the loaded model was **2.50 GiB p50** on QASPER and **1.93 GiB** on Natural Questions for every tested allocation at the reported precision. The fixed-depth result leaves the direct attention path open to a matched witness-edge intervention. [Layer metrics and physical timings](../../results/general_benchmarks_evidence_loss/layer-windows-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/layer-windows-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/layer-windows-scheduling.txt) · [Direct-access protocol](EVIDENCE_DIRECT_ACCESS.md)
