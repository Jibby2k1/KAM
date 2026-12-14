# Why did different gradients lead to almost the same first step?

Two models predict the same sequence. One helper sees how often the current word piece appeared in that sequence. The other gets the same measurements from another row at the same position. Each model has a nine-parameter helper that changes the odds of predicting a token ID absent from the prefix. We trained both, removed the helpers, and compared the resulting decoders.

![Relative distances at initialization and four saved checkpoints of two coefficients](paths.png)

**Left.** Each dot represents a CPU reconstruction of one initial batch (16 starts and two query rules). The distance is the Euclidean norm of the difference divided by the aligned vector’s norm. The two groups compare gradients and ideal first updates for the same sampled shuffles. The vertical axis is logarithmic.

**Right.** GPU measurements across 16 starts, two queries and two objectives. Lines show mean weights for a current token’s first occurrence and immediate repetition. Shading spans the 10th to 90th percentiles. The two features were selected after inspection to illustrate the divergence. The [full nine-dimensional measurement](paths.csv) uses every coordinate. Median cosine between the two heads went from 0.939 at step 128 to 0.815 at step 512. Median relative distance reached 0.585. These distances depend on the feature basis.

## A first-principles derivation

At zero head weights the probability assigned to the new group is independent of the helper. At one position let the residual $r_i$ be that probability minus the indicator that the target is new. For a feature $x_i$, the gradient contribution is $r_i x_i$. A uniform logit shift changes only the log odds between groups, so differentiating binary log loss gives this residual. Conditional smoothing bypasses the helper.

A shift by $k$ rows makes the batch sum $g_k=\sum_i r_i x_{i+k}$ with circular indices. Summing over all 32 shifts pairs every residual with every feature exactly once. Thus the shift average $m$ equals the gradient sum obtained using a constant batch-mean feature. Excluding the unshifted pairing gives

$$
\frac{1}{31}\sum_{k\ne 0}g_k-m=-\frac{g_0-m}{31}.
$$

The shuffle slightly overstates the aligned contrast with the batch mean by a factor of 32/31 in expectation. The identity survives adding positions and dividing by the number of targets. It does not replace a full-corpus average or apply unchanged once residuals depend on the shift.

AdamW at a zero parameter and with fresh moments takes a first step proportional to $-g/(|g|+\epsilon)$. For same-sign gradients with magnitudes $a\ge b>0$, the difference of the normalized magnitudes is

$$
\frac{a}{a+\epsilon}-\frac{b}{b+\epsilon}
=\frac{\epsilon(a-b)}{(a+\epsilon)(b+\epsilon)}.
$$

For example, with magnitudes 0.3 and 0.2 and epsilon equal to one hundred millionth, the normalized updates differ by about 0.000000017. If signs differ, the updates can point in opposite directions. Later moments, nonzero weights and changing inputs can break the initial agreement.

## What the measurements establish

Across all 32 cyclic shifts of every initial batch, no feature gradient changed sign relative to alignment. The smallest absolute coordinate was 0.0134. Against the actual sampled nonzero shift, the median gradient distance was 28.27%, while the ideal first-step relative distance was about 7.16 × 10⁻⁸ at epsilon 10⁻⁸. This last quantity is a double-precision formula applied to CPU reconstructions, close to float32 rounding scale. It cannot establish that two stored GPU updates differ.

The maximum absolute error of the rotation identity was below 1.7 × 10⁻¹⁶. A preliminary comparison between float32 autograd and a double-precision formula exceeded an absolute tolerance of 10⁻⁶. The maximum discrepancy was 1.121 × 10⁻⁶. We checked each implementation separately. Float32 training gradients matched a direct float32 calculation exactly and the double-precision derivation agreed with autograd within 2 × 10⁻¹⁴ for the aligned and one-step rotations.

[First-step summary](first.csv) · [All shifts and batch mean](first.png) · [Rotation proof](Rotation.lean) · [Adam proof](Adam.lean) · [Rotation audit](Rotation.log) · [Adam audit](Adam.log) · [Verification script](verify.sh)

The ten Lean 4.23.0 theorems with matching Mathlib verify the finite sums and scalar algebra above, including the bound using a positive lower magnitude. The 32-row corollaries assume the stated product equals 32 times the mean. The proofs do not certify PyTorch, the loss derivative, the data, convergence or generalization.
