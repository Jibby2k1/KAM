# Most of the missing controls were hard to find

On six early CPU fits, random controls matched local output sensitivity within a factor of 1.25 on 1/768 measurements. Spectral construction reached 768/768 within tolerance and 754/768 exact local matches. Of those 754, 585 stayed within tolerance for full-edit KL. A separate 54-fit GPU replay found 1.5–5.9% final coverage for the original random controls. These are intervention diagnostics, with no claim of improved prediction.

![Coverage after replacing random search with spectral interpolation](coverage.png)

The first three rows measure sensitivity to tiny changes. The last row checks whether that agreement survives erasing the full coordinate. Fourteen targets exceeded the computed maximum for the pair average. Requiring the two signs to agree individually reduced the number with an exact local match to 613/768. These measurements reuse the [same six CPU fits and recipients](../coordinate-controls/README.md), one start after 128 updates. The maximum relative discrepancy between the double-precision Jacobian and the earlier finite-difference sensitivity was 0.057%.

## What did the trained decoder actually use?

[Full GPU replay and checks](replay/README.md). Both decoder families showed greater immediate loss after deleting the supervised coordinate than after deleting the corresponding baseline coordinate. The average raw cost of deletion in the supervised models reached 49.7–93.5 millinats per target. This observation coexists with the [failure to improve ordinary prediction reliably](../piece-aux/README.md).

![Removal costs over training](replay/paths.png)

The GPU study used the original perpendicular controls. Its coverage was insufficient for the intended causal claim. The spectral analysis addresses this limitation at an earlier checkpoint on CPU. It does not establish coverage for fully trained models. The two cohorts use different starts and sample sizes. A fair control makes a better experiment possible. It does not tell us which direction helps prediction.

## From a coordinate to a range of sensitivities

Consider a whitened hidden state z = cu + q. The learned reader sees the scalar c. The direction u is unit length and q is perpendicular to it. A matched pair of sham edits moves by −c d±, with d± = a e ± b v, e = q/||q||, a = c/||q|| and b = √(1−a²). The vector v lies on the unit sphere perpendicular to u and e. Each edit preserves the reader value and matches the length and final radius of erasure. See the [first geometric check](../coordinate-controls/README.md).

Let G be the output Fisher matrix in these whitened coordinates. We compute it by differentiating all 2,046 logits along the 192 whitened axes at the same recipient. Subtract the mean row of the Jacobian under the model probabilities. The resulting matrix A gives G = Aᵀ diag(p) A. No observed next-token labels enter direction selection.

The mean of the two directional sensitivities is a² eᵀGe + b² vᵀGv. The terms linear in v cancel. Restrict G to the complement of e and u. Its smallest and largest eigenvalues therefore give the endpoints of the attainable interval after applying this affine transformation. Mixing their orthogonal eigenvectors with squared coefficients 1−t and t traverses that interval. When the target is outside we report the nearest endpoint and count it as an exact miss. Numerical exactness here means the target is inside the computed interval and the constructed sensitivity agrees within floating-point checks. This is an existence test in a chosen family of controls, not a confidence interval.

For both signs to match separately when ab is nonzero, the cross term eᵀGv must vanish. Restrict v further to the complement of Ge. In this analysis the secondary rule enforces that restriction everywhere. At zero displacement or a collapsed pair the additional condition is unnecessary. Matching the signs separately is stronger than matching their mean.

## Validation

The six CPU training traces, initialized probes, and optimizer summaries must match the earlier runs. The prefix-only double-precision decoder reproduces the immediate full-state logits at the edited site. The Jacobian test compares with the original float32 finite differences and a second double-precision step of 0.025. The same whitening and 64 recipients per source are used. The measurements share trained decoders, tokens and articles. No independent replication or inference across populations follows from their count.

The finite check compares the mean divergence KL(original || control) across both signs with KL(original || erased). This checks the size of the distributional shift under the model, not the benefit to the observed token. A match requires a ratio between 0.8 and 1.25. The full-distance check is reported among exact local matches. In these runs we retain no per-target outcome labels for the spectral comparison. One selected eigenvector interpolation is tested. Failing finite agreement for that example does not prove the absence of other finite matches.

## What is verified

[Lean source](proof/Spectrum.lean) · [Axiom audit](proof/audit.log). The finite proof covers cancellation, the condition for both signs, bounds under supplied endpoint assumptions, and interpolation given the required directions. It assumes the endpoint properties. Finding eigenvectors, calculating the network Jacobian and claiming downstream causal effects are outside the formal result.

[Aggregate table](aggregate.csv) · [Control construction](spectral.py) · [Measurement](measure.py) · [Coverage plot](chart.py). The table's signs rule imposes equal local sensitivity on each sign. Its finite check still uses their mean KL. The plot uses the pair mean rule. Download the adjacent coordinate-controls directory for the comparison CSV. The aggregate release omits individual prediction records and training arrays.
