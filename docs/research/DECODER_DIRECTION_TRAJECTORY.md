# When does a small decoder edit beat the full direction?

The rotated 16-direction edit gained **0.00254 bits per byte over
the dense edit** at 8,192 updates. It had no resolved advantage at
256, 2,048 or 4,096 updates. Every edit used the same norm within
each window across all four nonzero checkpoints. The difference
between the first and final measurements therefore cannot be
explained by the final edit having a larger norm.

| Continuation updates | Rotated gradient gain over dense (bits per byte) | Simultaneous 95% interval |
| ---: | ---: | ---: |
| 256 | −0.00039 | [−0.00120, +0.00057] |
| 2,048 | +0.00041 | [−0.00040, +0.00143] |
| 4,096 | +0.00059 | [−0.00050, +0.00168] |
| 8,192 | +0.00254 | [+0.00099, +0.00487] |
| 8,192 minus 256 | +0.00293 | [+0.00072, +0.00538] |

![Prediction gain, perturbation norm and overlap with the final fitted directions across training](../demo/decoder-direction-trajectory.png)

The rotated edit's largest observed gain over the unedited model is
at 2,048 updates, when the dense edit also helps almost as much.
Replaying the final mask at earlier checkpoints underperforms
refitting in point estimates. At 4,096 updates the final rotated
mask delivers less than one eighth of the refitted gain. Earlier
fitted masks share only 12.5–20.8% of their directions with the final
mask in the same fixed basis. These are descriptive observations at
four sampled checkpoints. The receiver state, donor change and loss
surface move together, so the experiment leaves the source of that
drift open.

## Measurement and formal objective

Three replay and broader-data checkpoint pairs start from identical
weights. Both arms have equal byte exposure at each step. The step-zero
checkpoint hashes and donor block deltas match exactly across arms.
We refit direction choices at each positive step using the original
48 calibration hosts and score 96 separate 256-byte windows from
96 fit-corpus hosts. These exclude the 224 hosts used in the three
previous intervention audits, as well as the earlier fit cohorts.
The four checkpoint contrasts and the endpoint change form one
20,000-draw paired bootstrap family over seeds and hosts. Contrasts
computed before and after arm aggregation agree. HPG 55068057 completed
all three seeds on one university RTX PRO 6000. The first submission
stopped at a table argument error before scoring. The rerun changed the
calling code and kept the frozen protocol.
[Aggregate data](decoder-direction-trajectory-aggregate.json)

Write δ for the donor's block change and g for the negative target-loss
gradient. Projecting δ onto a unit axis u gives first-order credit
(u·δ)(u·g). Lean verifies that this product equals the quadratic
form of the symmetric outer product (δgᵀ + gδᵀ)/2, and that credits
add for a collection of axes. Summing across calibration examples gives
a symmetric matrix whose leading eigenspace maximizes the unnormalized
local score over fixed-rank orthogonal projectors. Dose normalization
and finite-step effects require evaluation on separate data.
[Lean source](DecoderDirectionObjective.lean) · [Axiom audit](DecoderDirectionObjective.audit) · [Dose and rotation controls](DECODER_BASIS_DOSE.md)
