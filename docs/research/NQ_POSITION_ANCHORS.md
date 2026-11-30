# Does dense attention at the original evidence position improve answer F1?

Moving the annotated witness to the end of a Natural Questions article lowered open-answer F1 under both a 32-query Flash window and full Flash. This test changes only which query rows use dense attention and preserves the published articles' original token order. The selected positions use the gold annotations, so the result measures a mechanism under known evidence locations. [Witness relocation](NQ_WITNESS_RELOCATION.md#hipergator-answer-results)

## Locked design

Reconstruct the source prompt from the relocated views and verify its original token digest. Freeze the 36 articles eligible for four-request batches after exact work matching. Choose an adjacent pair of 32-query segments covering at least one annotated answer alias inside the witness. For the placebo, move the earlier segment outward by $d$ tokens and move the later segment by the same distance in the opposite direction. Require both resulting segments to sit inside the article, outside the annotated witness and the anchor segments, with no recognized answer alias. Set the selection by alias coverage, smallest feasible displacement and geometry before running the readers. The 12 excluded articles include both geometry exclusions and the incomplete final batch. This study reuses the oracle relocation cohort rather than constituting an independent replication.

Compare four readers at the same tokens and three fixed checkpoints.

| Reader | Dense rows |
| --- | --- |
| Tail 32 | Last 32 queries |
| Tail 96 | Last 96 queries |
| Witness anchors | Tail 32 and the adjacent witness segments |
| Placebo anchors | Tail 32 and the two symmetrically displaced segments |

Keep the first-block-protected shortlist for the other rows. The anchor arms compute the same sparse path and replace the selected attention outputs with causal Flash. They also pack the same number of key and value tokens and execute one extra Flash dispatch per layer. Different segment offsets can change tiling and occupancy. Measure first-decision and complete generation latency and peak allocation directly. Compare selected outputs with separately cropped causal SDPA and audit that altering padding beyond each prompt does not change its first decision. Rotate reader order and keep the author grader, checkpoints, cap and batches fixed.

## Exact arithmetic

For a segment of $w$ query rows starting at zero-based position $a$, the causal pair count per head is

\[
D(a,w) = \sum_{i=0}^{w-1}(a+i+1) = \frac{w(2a+w+1)}{2}.
\]

For equal-width segments, the sum depends on the sum of their start positions. The adjacent witness starts $a,a+w$ and the placebo starts $a-d,a+w+d$ have the same sum and therefore the same allowed pair count. The summed packed key lengths are also equal because each is its segment's start plus $w$. For a fixed selector determined from the prompt, switching between two causal implementations preserves prefix causality within the model. [Lean statements](ResponseTailWindow.lean) · [Fixture, GPU, and scoring runner](../../scripts/eval_kam_nq_position_anchors.py)

## Decision rule

The primary comparison is witness anchors minus placebo anchors on generated answer F1, with a paired article bootstrap conditional on the three evaluated checkpoints. Advance to a blind anchor selection method only if the estimated gain reaches five points and the 95% lower bound exceeds zero. Report F1, exact match and false abstention for all four readers. Tail 96 checks whether those extra rows belong near the response. Its causal dot-product cost varies with the prompt geometry and is measured separately.
