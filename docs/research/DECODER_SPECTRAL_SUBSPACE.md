# Fitting a predictive subspace for decoder edits

A 16-dimensional subspace fitted to the first decoder block's
target gradients lowered next-token loss more than every prespecified
control at both training checkpoints. Its gain over the best matched
rank-16 control, the rotated gradient selector, was **0.00444 bits per
byte at 2,048 updates** and **0.00458 at 8,192**. All intervals below
come from the same simultaneous 95% family.

| Control | Gain at 2,048 updates (bits per byte) | Gain at 8,192 updates (bits per byte) |
| --- | ---: | ---: |
| Unedited | +0.01089 [0.00657, 0.01596] | +0.00932 [0.00562, 0.01230] |
| Full donor direction | +0.00521 [0.00359, 0.00734] | +0.00649 [0.00346, 0.00918] |
| Rotated gradient selector | +0.00444 [0.00240, 0.00658] | +0.00458 [0.00280, 0.00643] |
| Donor-energy PCA | +0.00508 [0.00360, 0.00695] | +0.00654 [0.00360, 0.00928] |
| Unselected random subspace | +0.00878 [0.00538, 0.01291] | +0.00829 [0.00492, 0.01079] |

![Matched target-loss gains against five controls and the gap between first-order and actual gains](../demo/decoder-spectral-subspace.png)

We use 48 calibration hosts to fit each subspace and 96 different
fit-corpus hosts to score it. The 96 exclude 320 hosts used by
earlier audits as well as the original calibration and fit-audit
cohorts. We reuse three paired checkpoints per stage and normalize
every edit to the same per-window norm across both stages. The
recipient uses its own input and output tables and its own subsequent
blocks. All arms preserve beginning-of-sequence and padding slots.
A 20,000-draw paired bootstrap reproduces all contrasts whether
subtracting before or after arm aggregation. HPG job 55073134
completed all seeds on one university RTX PRO 6000.

## What the eigenvectors select

Let δ be the change proposed by the donor block and g the negative
loss gradient of the recipient. Projecting δ into a 16-dimensional
space retains the part in that space. For each unit axis u, the
first-order prediction is the product (u·δ)(u·g). Summing this product
over calibration tokens gives a symmetric quadratic form. Its leading
16 eigenvectors maximize the unnormalized first-order score across
16-dimensional orthogonal projections. The fitted score matched
the leading eigenvalue sum in every seed and stage.

Lean verifies the eigenvalue cutoff bound for projector weights. The
weights lie between zero and one and add up to the rank. If there is
a positive gap after the leading eigenvalues, each unit of weight
outside the leading space costs at least that gap in the local
objective. The proof treats the finite weight conditions as
hypotheses. Its scope is the unnormalized first-order objective.
Measured loss is a separate finite-dose outcome. At 8,192 updates
the spectral edit's measured gain was 0.00932 bits per byte versus
0.01790 predicted at first order. [Lean cutoff proof](DecoderSpectralBound.lean) · [Axiom audit](DecoderSpectralBound.audit) · [Gradient identity](DecoderDirectionObjective.lean)

The two fitted spaces retain about 25.7% of their projected
energy in common, measured by the squared Frobenius norm of
their basis overlap divided by 16. Moving the earlier space to
the 8,192-update checkpoint gives a point gain of only 0.00158
over the unedited model, versus 0.00932 for the local fit. The
cross-stage results are descriptive. All outcomes here come
from a fit-corpus audit, so publisher transfer and actual gains
from training added parameters are open. [Aggregate results](decoder-spectral-subspace-aggregate.json)
