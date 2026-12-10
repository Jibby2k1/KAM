# Does extending embedding rank pay off over continued training?

Gradient-aligned growth preserved the starting predictor and improved one
fit-audit SGD step in the earlier pilot. It missed the 512-update test.
The lower confidence bounds fell below the 0.005 bits-per-byte margin
against all three controls.

| Control | Development gain from aligned late growth | Simultaneous 95% interval |
| --- | ---: | ---: |
| Random late growth | −0.00067 | [−0.00364, +0.00184] |
| No growth | −0.00135 | [−0.00567, +0.00129] |
| Rank eight from initialization | −0.00684 | [−0.01619, +0.00122] |

All continuations used three paired seeds, 512 matched minibatches, and
1,048,576 target bytes per fit. The development panel has 128 hosts and
169,468 scored bytes. The late-growth and early rank-eight controls have
2,206,584 parameters. The no-growth baseline has 2,188,680. AdamW was
restarted in every arm because the checkpoints contain model weights.
Each rank-eight control exposes the same final rank budget. The early
control trains all eight directions over the original 2,048 updates.

![Development loss and effective embedding rank over capacity continuation](../demo/rank-growth-continuation.png)

The appended block grew while remaining geometrically distinct. In aligned
growth, the mean smallest coefficient-space angle was 80.6 degrees on the
input side and 76.8 degrees on the output side after 512 updates. The input
and output effective ranks reached 1.14 and 1.15, respectively, using entropy
of normalized squared singular values. In a frozen replay, removing the
appended block increased development loss by 0.0040 bits per byte. Removing the
original block increased it by 1.1950. The early rank-eight control relied
more on its additional block. The corresponding removal there cost 0.1487
bits per byte. These effects are within trained models.

## Why gradient capture and learning can differ

A zero-moment AdamW restart uses the first observed gradient and its square
as the bias-corrected first and second moments. In the zero-epsilon limit,
for a new direction initialized at zero, its first update normalizes the
coordinate by the gradient magnitude. The first-order loss reduction per
unit step therefore sums the **absolute** gradients across coordinates.
An orthogonal rotation of a coefficient basis preserves the sum of their
**squares** and can change that sum of absolute values. For example, the
coordinate pairs (1, 0) and (3/5, −4/5) both have squared energy one, and
their absolute totals are one and 7/5.

Lean verifies the moment identities, scalar credit, and concrete rotation
example. This is a property of the idealized first step. The measured
no-growth restart moved mean dev loss from 2.725 to 2.860 bits per byte
at update one before recovering. This study did not compare against
continuation with the original stored moments. [Lean proof](AdamWRestartGeometry.lean) · [Axiom audit](AdamWRestartGeometry.audit)

HPG array 55039308 completed on the university-wide RTX6000 partition.
A separate arm-first bootstrap reproduced all six development and fit-audit
intervals. [Aggregate scores and trajectories](rank-growth-continuation-aggregate.json)

## Preserving optimizer age when adding parameters

A controlled PyTorch fixture extends a parameter after 2,048 AdamW steps.
Keeping the old parameter and adding a fresh optimizer parameter group
reproduces the old continued update and the new age-one update exactly.
Packing the new coordinates with zero moments into the old parameter
gives them the old step counter. With beta values 0.9 and 0.95, that
reduces their first update to about 44.7% of the age-one update in the
fixture. Lean checks the limiting squared scale of one fifth. The
fixture supplies an implementation check for future stored-moment
growth tests. [CPU fixture receipt](adamw-rank-append-fixture.json)
