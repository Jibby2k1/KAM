# What the constraint proves

Suppose two tokens start with t. Let their logits be a and b. Adding the same number d to both makes their odds exp(β(a+d)) / exp(β(b+d)) = exp(β(a−b)), for fixed inverse temperature β. This also holds for every pair in the group. It follows that the head can change the total probability of a group without changing any conditional probability inside it. The decoder must stay frozen. Independently recalibrating a model can change the odds.

This is equivalent to adding d to the log of the group’s unnormalized probability at unit temperature. Training on the exact token and training on the first-byte group then have identical gradients with respect to the group head. The remaining loss is constant. The histogram intervention adds a distinct target that encourages the group forecast to resemble the training frequencies.

## What the unrestricted heads learn

Take the effective matrix mapping the 102 features to changes of all 2,046 logits. Subtract the mean column from each feature row because a common logit shift is invisible. In each row and first-byte block, replace the entries by their mean. The sum of squared entries of the projected matrix divided by that of the centered matrix measures the share explained by first-byte groups. This is a property of the weights in the chosen feature coordinates, not a fraction of loss explained.

The block mean is the best constant in squared distance. Expanding the distance to any proposed constant separates the distance to the mean and the squared distance of that constant from the mean. The cross term vanishes. [Lean](GroupHead.lean) checks this identity and minimality as well as the odds, mass and conditional identities. It does not prove a generalization guarantee.

The group and shuffled heads have rank at most 12. The token head has rank at most two. The shared input has 96 frozen hidden coordinates, an intercept and five fixed quadratic features. All three parameter counts are exactly 4,296 because 12 × (102 + 256) equals 2 × (102 + 2,046). The shuffled head is the rank-matched comparison. Intercept-only has 256 weights.

## What projection does chance explain?

For a fixed centered row with squared length E, uniformly permute its n entries. One entry has expected square E/n. Two distinct entries have expected product −E/[n(n−1)] because all ordered products sum to zero and diagonal products sum to E. In a group of size k, the projected squared length is the squared sum divided by k. Its expectation simplifies to E(n−k)/[n(n−1)]. Summing over G groups leaves fraction (G−1)/(n−1), or 255/2045 = 12.47%, regardless of the size imbalance. This is an expectation under relabeling fixed weights, not a significance threshold or a control for frequency. [Three algebra checks](ProjectionNull.lean) verify the centered sum and simplifications. The sampling argument is analytic.
