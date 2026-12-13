# Can a later layer change an earlier representation?

Yes, in these small models. During evaluation, the first layer runs before the second. During training, however, both adapt to the same prediction objective. To measure this coupling, hold the first layer's rule fixed and let the second layer either subtract or stay nonnegative during training. Compare the resulting layer-one outputs on the same eight development windows. This is an exploratory diagnostic after opening the PNNL results.

![Learning curves and similarity differences](feedback.png)

Each map shows changes in relationships between 32 states, four per window. On the diagonal a change measures relative squared length. Off the diagonal it measures a change in centered inner product. Maps average over both settings of the first layer. These are measurements in the full hidden space, without a projection into two dimensions. The checkpoints on the left have equal spacing for readability.

## Measuring common structure

Let H contain the 32 hidden states after subtracting the average vector. Divide its Gram matrix HHᵀ by its Frobenius norm to get G. This removes overall scale and makes the comparison invariant to hidden coordinate rotations. For each matched pair define D as G with layer two signed minus G with layer two clamped. Its squared length is twice one minus the linear centered kernel alignment between the two sets of states.

The difference was exactly zero at initialization. At update 2,048, the root mean squared length of D was 0.021–0.022 at width 192 and 0.023–0.026 at width 384. Most movement varied across runs. To see what was shared, take the mean inner product of differences across pairs of fits sharing neither start nor data order. Divide by the mean squared length. This ratio is 1 for identical nonzero differences and can be negative. The final ratios ranged from 0.032 to 0.036 at width 192 and 0.101 to 0.106 at width 384. All stayed positive on deleting any single start or order. The sign-reversal reference put each at 2 of 64 assignments, the smallest attainable two-sided tail for six starts. The comparisons are dependent and exploratory.

## Could vector lengths explain it?

After inspecting the maps we normalized each centered state to unit length and measured off-diagonal cosine changes. Their root mean square was only 0.0042–0.0047. The agreement ratios remained positive at 0.030–0.047 across all eight settings, including positive results on leaving out each four-state block from the already centered comparison. That deletion retains the original centering. The apparent width difference was much smaller. The cosine between the average change maps for the dot and radial models was 0.714 at width 192 and 0.627 at 384. These comparisons share probe texts, starts and orderings.

The intervention changes what enters layer two after training. This could involve gradients, embedding changes or global clipping. These measurements do not establish that the changed geometry caused the loss improvement, or that this pattern generalizes beyond eight probe windows.

[Analysis plan](PLAN.md) · [Trajectory](trajectory.csv) · [Length control](cosine.csv) · [Checks](check.log) · [Code](study.py)
