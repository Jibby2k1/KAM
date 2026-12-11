# A small causal answer subspace transfers across table articles

Earlier full-state transplants showed where one answer-position residual sufficed to change the choices in a table fact swap. Here we fit a direction on the signed differences from those 24 opened SQUALL articles and intervene on 32 other articles. The 32 were unused for fitting or patching, and had previously contributed to the frozen-reader transfer assessment. The same three frozen endpoints are paired across protected and Flash. The experiment uses genuine donor residuals from the other input and is a mechanistic intervention.

## Fit and controls

For each block and attention mode, compute the changed-minus-factual activation for each candidate in its own prompt. Subtract the old-answer candidate's change from the new-answer candidate's change. The mean across fitting articles supplies rank one. Add the first three singular directions orthogonal to that mean to obtain rank four. Test the projected donor delta and its orthogonal remainder in both meanings of the counterfactual. Use a sign-and-coordinate permutation at the same dose, a projection onto the frozen Yes-minus-No unembedding, and a basis fitted under the other attention mode. No held labels or patch scores select a basis, threshold or paper.

## Prespecified block-16 result

| Attention | Recipient answer | Full donor | Rank one | Rank four | Remainder | Permuted rank four | Rank-four donor-answer flips |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Protected | Original | 4.72 | 4.61 | 4.53 | 0.18 | 0.21 | 88/90 |
| Protected | Changed | 4.75 | 4.62 | 4.54 | 0.19 | 0.23 | 89/90 |
| Flash | Original | 5.03 | 4.94 | 4.84 | 0.19 | 0.25 | 92/93 |
| Flash | Changed | 5.07 | 4.93 | 4.88 | 0.18 | 0.28 | 93/93 |

Numbers are paper-paired mean movements toward the donor answer in logits. The flip denominators count competent unedited pairs across all three frozen endpoints. The rank-four intervention beats the norm-matched permutation by 4.32–4.60 logits, with paired 95% lower bounds of at least 3.50. It recovers 95.6–96.2% of the full mean step and carries 53–56% of donor squared norm. Rank one descriptively recovers 97.1–98.2%. The orthogonal remainder produces zero answer flips in competent pairs, and the single unembedding direction moves the score by at most 0.11 logits. The basis fitted under the other attention mode yields 4.56–4.85 logits of movement, within 0.04 logits of the mode's own rank-four mean. Block 24 exhibits a similarly compact response. All four prespecified block-16 checks pass. [Matched counts, intervals and data roles](SQUALL_SUBSPACE_TRANSFER_RESULTS.json)

![Projected donor evidence components and matched controls in four attention-by-recipient panels](../demo/squall-subspace-recovery.png)

## Why the effects do not add by definition

Let the donor step be the sum of its projection and its orthogonal remainder. On a linear readout, each step's score change adds exactly. On a nonlinear suffix, the whole score change includes the mixed finite difference between those interventions. A two-coordinate product is a simple example. Starting from zero, either coordinate move alone has zero effect, yet moving both changes the product. Thus recovery percentages describe separate causal interventions on a fixed recipient. They are not a partition of model capacity or of a learned prediction. The experiment supports a transferably small donor subspace in these table readers. The donor coefficient is supplied by an intervention and still needs an inference-time estimator before it can act as an architectural correction. [Lean identity and counterexample](SubspaceInteraction.lean) · [Axiom audit](SubspaceInteraction.audit)

A layer-by-layer follow-up measures this direction on held edit contrasts. Genuine edits already align at block 16, with almost identical fitted directions in protected and Flash. [Geometry, sham controls and layer plot](SQUALL_LAYER_GEOMETRY.md)
