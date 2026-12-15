# Does initialization help, or is Adam sensitive to the axes?

Both effects occur in this small sign-binding experiment. When we made the two starting projections perpendicular, the model recovered more complete sign sets on average. That benefit survived a change of coordinates and an optimizer designed to respect rotations. It did depend on the starting weights.

![Paired outcomes for two initializations](frames.png)

Each of 32 starts was trained on 12 independently drawn sets of 64 magnitude pairs. A test point counts only when the model correctly handles all four sign choices for that pair. The same 8,281-pair grid from the [earlier study](../spline-binding/) was used throughout. The training draws and starts were new. This grid and task were already known.

## Controlled results

We keep the first projection, affine skip, initial readout and projection lengths fixed. The second projection is either independently oriented or perpendicular to the first. Both projection offsets start at zero. We train all weights for 300 full-batch steps. Values are mean complete-set accuracy and simultaneous intervals for the paired gain, in percentage points.

| Optimizer and coordinates | Independent | Perpendicular | Gain [interval] |
|---|---:|---:|---:|
| Adam | 89.72% | 98.69% | 8.98 [4.16, 13.89] |
| Adam, axes rotated 22.5° | 90.98% | 98.47% | 7.49 [2.75, 12.48] |
| Shared second moment | 91.00% | 98.12% | 7.13 [2.12, 12.40] |
| Shared moment, axes rotated | 91.00% | 98.12% | 7.13 [2.12, 12.40] |

The improvement was positive on every training dataset after averaging over starts. Looking the other way, with Adam, 16 of 32 starts improved after averaging over datasets, 13 tied and three declined. With the shared moment those counts were 13, 15 and four. The mean benefit comes mainly from avoiding some poor solutions. The median paired improvement across starts was only 0.011 percentage points for Adam and zero for the shared moment. Many pairs overlap in the figure.

Perpendicularity alone is insufficient. Two perpendicular projections along the original axes were weaker than the perpendicular sum and difference of the inputs by 9.62 points under Adam and 9.66 with the modified update. The latter orientation directly encodes the task symmetry.

## Change the coordinate system without changing the problem

Apply the same rotation to the inputs and each starting two-component weight vector. Their dot products agree, so the model starts with the same predictions. After training, rotate the parameters back before comparing them.

Ordinary Adam rescales coordinates individually. At step one a gradient (1,0) gives a normalized first component 1/(1+ε). Rotate by a matrix with cosine 3/5 and sine 4/5. Rotating the update gives a first component (3/5)/(1+ε). Updating after rotation gives (3/5)/(3/5+ε), which is larger. This difference is enough to show that the rule depends on the axes.

Instead, keep the first moment vector and average the two squared gradients when updating its second moment. Squared length is rotation invariant. Both coordinates then use the same denominator. We did this for the affine skip and both projection vectors. Biases and output multipliers retained their individual second moments.

With independent projections, ordinary Adam changed 0.782% of binary grid decisions on average under rotation. With the paired moment, all compared grid decisions matched in every condition and the largest final parameter distance after undoing the rotation was below 2 × 10⁻¹⁴. This numerical check does not establish better predictions. For example, the paired update gave slightly lower average scores for the perpendicular initialization.

[Lean](Frame.lean) checks squared length, the shared moment recurrence, a shared scalar update, and the first-step counterexample. [Axiom audit](Frame.log) used Lean 4.23.0. The derivation assumes that gradients transform with the coordinates. It does not prove convergence, a complete optimizer implementation or invariance under arbitrary changes of representation.

## Reproduction

Run study.py, analyze.py and check.py in order with Python, CPU PyTorch and NumPy. Plotting additionally needs Pillow and Arial. The study replays the ordinary update against PyTorch Adam on four examples. Independent NumPy scoring verifies the final predictions and all six paired intervals. The design crosses 12 draws, 32 starts, four initializations, two optimizers and two coordinate systems for 6,144 fits. Intervals use 50,000 paired resamples of datasets and starts, adjusted over six comparisons. Repeated points of the deterministic grid are never treated as independent observations.

[Protocol](PLAN.md) · [Scores](scores.csv) · [Intervals](effects.csv) · [Parameter distances over time](motion.csv). I, O, X and P denote independent, perpendicular random, coordinate axes and sum/difference frames.
