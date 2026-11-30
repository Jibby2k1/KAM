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
