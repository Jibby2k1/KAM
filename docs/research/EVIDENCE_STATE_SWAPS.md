# Where does the answer-facing state carry the response to evidence?

A fitted probe measures what can be read at a layer. Swapping actual states and continuing the model forward measures whether the rest of the model uses those states. Use the 44 QASPER removals and 56 Natural Questions witness removals from the frozen readout comparison. Each shares the full question suffix with its same-length sham. Keep each case, checkpoint, and attention policy fixed while replacing answer-facing rows between the two views. [Frozen cohorts and controls](MULTILAYER_EVIDENCE_PROBE.md)

Swap either the final prompt row or all final eight prompt rows immediately after Llama layer 8, 16, 24 or 32. The last eight rows are already dense in the 32-query response policy at the fixed generation cap. Measure the original abstention-token margin and the previously locked wide affine score under the 32-query and full Flash paths. Test both directions of every swap. A self-swap in the first batch must leave the final state and logits bitwise unchanged. A layer-32 swap must reproduce the donor's final state and logits on every batch.

## What the swapped outcomes measure

Let $z_{RR}$ and $z_{SS}$ be the two ordinary scores for removal and sham. Index the crossed score by the host view followed by the donor view. The difference between the unmodified scores has a symmetric decomposition.

$$
z_{RR}-z_{SS} =
\frac{(z_{RR}-z_{RS})+(z_{SR}-z_{SS})}{2}
+ \frac{(z_{RR}-z_{SR})+(z_{RS}-z_{SS})}{2}.
$$

The first term measures the mean effect of changing donor rows while holding the host fixed. The second measures the remaining host effect with the donor held fixed. It can include information carried by other rows and later attention. Report both terms in score units to avoid dividing by a paired margin near zero. Treat layers 8, 16 and 24 and both patch widths as mechanism contrasts. The final-layer identity tests the intervention. This benchmark reuses the frozen evidence-edit cohorts and does not score natural abstention or answer F1. [Lean decomposition and bounds](SufficiencyProbe.lean) · [Evaluation source](../../scripts/eval_kam_evidence_state_swaps.py)

## HiPerGator results

Results use the original abstention-token margin. The transported term measures the effect of replacing the final eight prompt states while continuing each model on the host view. Layer 32 reproduces the full ordinary edit margin by construction and serves as an exact intervention check.

| Evidence edits and reader | Ordinary edit margin | Transport after layer 8 | Transport after layer 16 | Transport after layer 24 |
| --- | ---: | ---: | ---: | ---: |
| QASPER, 32-query Flash | 0.802 | −0.029 | 0.495 [0.231, 0.799] | 0.545 |
| QASPER, full Flash | 1.292 | 0.063 | 1.015 [0.586, 1.489] | 0.980 |
| Natural Questions, 32-query Flash | 1.060 | 0.020 | 1.035 [0.622, 1.493] | 0.815 |
| Natural Questions, full Flash | 1.668 | 0.068 | 1.637 [1.060, 2.270] | 1.301 |

In Natural Questions the layer-16 exchange left a mean host effect of **0.025 logits [−0.188, 0.242]** with the 32-query reader. Swapping only the final row at that boundary transported **0.586** instead of **1.035** logits. QASPER retained a larger host contribution, **0.307 [0.101, 0.535]** with the 32-query reader. An intervention at layer 16 can recover information carried by multiple nearby states. This does not identify the attention computations that supplied it.

All **768** self-swapped rows and **2,400** final-layer donor checks reproduced the expected logits and final states bitwise. The matched follow-up changes which layers receive a dense query budget. [Complete table and intervals](../../results/general_benchmarks_evidence_loss/state-swaps-summary.json) · [Original accelerator receipts](../../results/general_benchmarks_evidence_loss/state-swaps-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/state-swaps-scheduling.txt) · [Layer allocation follow-up](MATCHED_LAYER_WINDOWS.md)
