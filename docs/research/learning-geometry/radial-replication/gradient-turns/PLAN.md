# Do large local turns survive aggregation?

Freeze before measuring the tails. Replay first-layer full I and reflected R trajectories for 46101–46109. Keep all original hyperparameters and data, including opened panels. Require exact agreement of every previously archived array, including train, dev and prediction traces. This is a mechanism diagnostic. No new predictive comparison or scale increase.

For each key compare x (dot contribution) and y (full derivative) at the same state and upstream gradient, before applying the intervention. Evaluate the last 512 updates as primary, earlier intervals, head indices and zero-norm diagnostics as descriptive. Measure angles over the stored float32 components via double reductions. A zero length contributes zero to cosine and is excluded from the numerator of angle rates. Test the earlier lower bound per start with the original zero convention. Record both zero vector and float-norm collapse. Measure summed incoming attention, including the mass on measured zeros.

Primary paired R minus I endpoints per start, pooling heads and steps within start
1. Fraction of all keys turning strictly over 45 degrees.
2. Fraction of summed squared y lengths on those keys.
3. One minus pooled cosine after mapping x and y through the shared linear key weight Jacobian. Compute weight gradients per batch by summing outer products with normalized inputs in float32, then accumulate inner products in double over steps and heads. Exclude bias, clipping and Adam. This tests the difference between candidate gradients on each path, before actual reflection.
4. Increase in cosine loss attributable to opposed radial signs minus increase attributable to residual misalignment. With radial projections a,b on the unit key, the sign contribution is 2 max(0,−ab) divided by the product of lengths. Assign degenerate pairs to residual. Only attribute primary importance to sign if this contrast and the total mean cosine loss change are positive in at least eight starts and clear adjusted intervals.
5. Total mean cosine loss increase.

Resample nine paired starts with replacement, 200000 draws PCG64 49201. Use Bonferroni percentile intervals over five endpoints and require at least eight agreeing starts. Conclude propagation through aggregation only if the first three pass positively. A reversal or unresolved effect at any step limits that claim. No inference about generalization or the final optimizer step. Report the projected result and both local rates even on failure. Distinguish angle counts from energy and identify whether the same tokens contribute. No extrapolation from these two arms to the other gradient interventions.
