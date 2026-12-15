# When a large parameter change barely moves the model

![Two nearly opposing features and their residual](cancellation.png)

At each step the reader knows how many different tokens have appeared. It also knows the logarithm of how many are left. With a vocabulary of 2,046 and at most 150 positions, the second feature is almost a straight descending line in the first. The curve on the right becomes visible by canceling the line and enlarging the vertical axis a hundredfold. This geometry is built into the features before any model learns.

## A controlled edit

Call the standardized inputs u and v. Add 0.01/√2 to both weights, or add it to the first and subtract it from the second. Both edits have length 0.01. Before clipping, the change in the reader's multiplier is exactly 0.01(u ± v)/√2 regardless of its remaining weights.

| Sample | Prefix positions | RMS change, same sign | RMS change, opposite sign |
|---|---:|---:|---:|
| Calibration abstracts | 19,200 | 0.00005447 | 0.014142 |
| Other abstracts | 19,200 | 0.00005556 | 0.014283 |
| Kubernetes | 15,000 | 0.00005418 | 0.014133 |

All panels use the calibration means and standard deviations. On Kubernetes the ratio is 260.85. Counting distinct tokens independently using sets reproduced the ratio to three significant figures. The CPU reconstruction differed from the original GPU feature means and standard deviations by at most 9.1 × 10⁻⁹. This ratio measures sensitivity of the unclipped scale. Clipping can shrink either response. It does not establish a ratio for loss, attention or model quality.

## Why cancellation is guaranteed in the idealized case

For this bound only, standardize in exact arithmetic on the sample being measured and require nonconstant counts. Let N be the number remaining and let ρ be its correlation with log N. The distinct count is 2046 − N. Consequently the two squared responses, apart from 0.01², are 1 − ρ and 1 + ρ.

1. Take all unordered pairs of sample positions. Within a pair write x ≤ y for the two remaining counts, d = y − x and e = log y − log x. Since 1896 ≤ x ≤ y ≤ 2045, we have 1896e ≤ d ≤ 2045e.
2. Sum the nonnegative products (d − 1896e)(2045e − d). With a² = Σd², b² = Σe², c = Σde this gives a² + 1896·2045 b² ≤ 3941 c.
3. Completing the square yields 52²(ab − c) ≤ ab + c. By the pairwise covariance identity, Σ over i < j of (xᵢ−xⱼ)(yᵢ−yⱼ) equals n times the centered cross-product sum. Thus c/(ab) = ρ. The opposite-sign RMS is at least 52 times the same-sign RMS. This inequality also covers exact cancellation.

[Lean](Direction.lean) checks the log secant, finite sum and final numerical inequality. The pairing, standardization and link to the implementation are explained above. [Axiom audit](Direction.log) used Lean and Mathlib 4.23.0 with warnings as errors.

## What the trained readers agree on

We also replaced all ten history and position slopes with their average across the other 15 training starts. On Kubernetes this saved 96.95% of squared error against zero in reconstructing the new-token history contribution and 82.93% for seen tokens. Using only the other query type saved 96.22% and 83.11%. The new-token contribution was smaller to begin with (RMS 0.00332 versus 0.01137). A high percentage can describe a small signal.

These are deterministic summaries on opened panels, before the four decoder features, intercept and clipping. They describe a portion of a learned function. The two-feature cancellation alone follows from the input design and cannot explain how the network learned. See [edit magnitudes](edits.csv), [function reconstruction](function.csv) and [the earlier parameter comparison](../reader-directions/).
