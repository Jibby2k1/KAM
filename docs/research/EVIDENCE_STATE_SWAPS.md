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
