# Two bends can recover a binding rule. Will training find it?

A model can fit every example in a small sample yet learn the wrong shape. On a designed two-address problem, one projected bend often learned a diagonal band. We could repair the geometry using two complementary projections. Simply adding the second bend at random rarely produced a reliable solution.

![Decision surfaces from the first start](surfaces.png)

## The task and the proof

In the bottom row, route to address one if the signs of x and y agree, address two otherwise. We score a magnitude pair only when all four sign combinations have the correct strict margin.

- A gap f(x)+g(y) cannot solve a full quartet. The two diagonal gaps sum to the same value as the other two. Both diagonals cannot be positive if both other gaps are negative.
- Two piecewise linear functions suffice after mixing coordinates. Compare |x+y| with |x−y|. Their squared difference in the sense of the first square minus the second equals 4xy. The difference in magnitudes therefore has the sign of the product, with ties on the axes.
- In a separate one-dimensional three-point example, an affine query compared against two fixed keys yields an affine gap, even with a fixed key penalty such as squared length. Its midpoint is the mean of its endpoints. It can get at most two of the outer / center / outer choices correct. A single hinge giving |x|−1/2 solves all three, with a positive margin over entire bands. A strictly increasing remapping of a final scalar score preserves rankings.

[Lean statements about scores](Spline.lean) · [Axiom audit](Spline.log) · [Two-bend identity](Pair.lean) · [Axiom audit](Pair.log). Lean 4.23.0, warnings as errors. These are fixed-input representational statements. Earlier layers may already combine features. No convergence, sample complexity or transformer superiority follows from these identities.

## Why checking the whole grid matters

For training we drew 64 magnitude pairs in [0.50, 0.82] and included every sign combination. Evaluation started with 128 pairs in [0.83, 1]. We then inspected the surfaces and added a diagnostic grid from 0.10 to 1 in increments of 0.01, 8,281 magnitude pairs. All four signs must be right. The separated subset requires magnitudes differing by at least 0.60. Values are medians over ten starts. The grid is exploratory and overlaps the training range.

| Model | Initial evaluation | Full grid | Separated |
|---|---:|---:|---:|
| Separate univariate bends | 0% | 0% | 0% |
| One bend after learned projection | 100% | 78.4% | 7.4% |
| Two linear experts with a learned soft gate | 100% | 71.1% | 58.4% |
| Same experts with hard routing at evaluation | 100% | 77.6% | 52.2% |
| Explicit product | 100% | 100% | 100% |
| Joint additive and product | 100% | 100% | 100% |
| Additive first, product second | 100% | 100% | 100% |

The explicit product has the answer built into its features. Joint and staged versions show that a useful interaction can be added after fitting simpler parts. Equal total updates give fewer per component in the staged model. Neither this comparison nor this small gated mixture tests large-scale modular language training.

## Does knowing a good basis matter?

We trained a linear skip plus two absolute values of affine projections, each with a learned multiplier. We held the optimizer and 300 full-batch steps fixed and changed initialization. Success means at least 95% complete sets over the grid.

| Two trainable projections | Successful starts |
|---|---:|
| Original random affine | 1/10 |
| Independent random directions, matched length | 5/10 |
| Coordinate axes | 4/10 |
| Random orthogonal frame | 9/10 |
| Orthogonal frame at 22.5° | 10/10 |
| Sum and difference | 10/10 |
| Sum and difference at original random lengths | 6/10 |

The original random start includes random offsets. The remaining rows use zero offsets. Matched lengths are √2 except in the last row. The comparison of independent random directions with random orthogonal frames fixes both length and offset. Axes are also orthogonal, so orthogonality alone is insufficient. With broader training magnitudes in [0.1, 1], the original random initialization still succeeded in only one of ten runs. The designed pair supplies prior knowledge. Ten starts on one designed problem do not establish a general advantage.

## What the other rows reveal

In the first row the label depends on whether |x| is large. The sign of y always matches x during training. Flipping only y reduced median complete-set success from 100% to zero for both the product and learned experts. Separate bends stayed at 100%. Training on both signs of y restored the experts, while the product alone failed. The second row shows this corrected training distribution.

A further control exposed an initially mistaken assumption. Identical experts produce the same output for any mixture, but a nonconstant gate can give them different gradients. Our first symmetry assertion failed. We retained that initialization and added a fully symmetric case. Equal experts with a random gate succeeded in all ten starts on the original binding test. Equal experts with a gate fixed at 50/50 by symmetric initialization stayed identical and failed. Reassigning learned gate outputs to different inputs reduced median binding success to 10.2%. The gate mattered, and it still learned a brittle rule.

## Reproduction

Run test.py, robust.py, grid.py, pair.py and control.py in order, then picture.py with the indicated fonts. Python, PyTorch, NumPy and Pillow suffice. The inputs are generated locally. Each family used 10 starts and Adam at 0.05. The models have different sizes. [Original protocol](PLAN.md) · [Corrections](AMENDMENT.md) · [Grid](GRID.md) · [Two bends](PAIR.md) · [Initialization checks](CONTROL.md) · [Grid scores](grid.csv) · [Per-start controls](controls.csv).
