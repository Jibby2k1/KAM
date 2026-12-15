# The same correction changed from useful to harmful on unfamiliar text

**At eight updates, restoring the learned query correction helped on every sample. At 512 updates, restoring it helped on the two familiar sources and hurt on the two external ones. Both the straight-line component and the bend showed that split.** The earliest gains on external text were tiny. Training the bend separately did not clear our transfer test.

![Credit for the two components over training](onset.png)

The random and diagonal trajectories nearly overlap. At update 8 the saving for the full correction was just 0.0053 millinats per target on Kubernetes and 0.0077 on Europe PMC with random axes. The full correction and the affine part each cleared the positive direction rule across eight comparisons. The bend alone did so only on Reuters. At 32 updates none of the restoration comparisons cleared the rule. By 128, the affine component hurt on Kubernetes in both orientations. At 512 the full split passed for the first time at a measured checkpoint. The experiment does not time a precise transition or test the difference between checkpoints directly.

## An edit and a training comparison answer different questions

On Kubernetes with random axes, restoring the full branch cost **4.129** millinats per target, adjusted interval 2.419 to 5.757. Yet training the full model instead of dot cost just **0.378**, interval −1.410 to 2.000. How can those numbers fit together?

| Comparison | Savings in millinats per target |
|---|---:|
| Use the full model with its correction switched off instead of dot | +3.751 |
| Restore its correction | −4.129 |
| Combined difference against dot | −0.378 |

The first row is a descriptive subtraction. Switching off the branch keeps everything else the network learned alongside it. Those weights can differ from a decoder trained without the branch. The arithmetic establishes cancellation in the measured losses. It cannot tell us whether the rest of the model deliberately compensates or which weights explain the difference.

## Was the bend the problem?

In that same Kubernetes model, the affine part cost 2.582 and the residual cost 1.548 millinats under the two-order attribution below. On Reuters they saved 1.968 and 1.744. Removing every linear contribution at the input to training would be a different intervention. We tried the narrower change of subtracting the initial affine fit from the branch.

![Independent models trained on the full, affine or residual transformation](onset-models.png)

The full correction beat dot in all four familiar comparisons. The savings were small, 1.21 to 1.59 millinats per target, about 0.12–0.16% in perplexity. Residual-only training beat dot in three of four familiar comparisons. No endpoint contrast qualified on the external samples, including residual versus dot, residual versus the mismatched projection, or periodic refresh versus fixed residual. Failure to resolve a difference is not evidence of equivalence.

## The reference moved during learning

Using the same probe inputs throughout, we recalculated the affine fit on the original training batch at each checkpoint in the full model. At eight updates, doing so reduced squared feature error on the probe by 0.50% of total squared feature magnitude. At 512 it saved 19.91% of that magnitude. These are unweighted averages over two orientations, two blocks and 16 starts. The residual from the original split then contained 45.48% of total squared feature magnitude. A fixed residual can acquire a substantial linear component as its inputs change. The refresh training arm followed a different trajectory and made three updates to its fit. Its prediction comparison stayed unresolved.

[Try the switches](https://www.raulv.dev/KAM/results.html#query-onset) · [Earlier weight transfers](../readout-factor/)

## How the split works

Take two query coordinates q. Form two features by projecting onto a fixed pair of perpendicular directions V and taking absolute values. Call the result B(q) = |Vq|. On the first training minibatch, fit each feature with an affine function of the two coordinates, including a constant. Call the fit A. The residual R = B − A is the part the straight-line fit missed on that batch. The full query adds W(A + R). W starts at zero.

An example in one dimension makes the distinction concrete. For inputs −1, 0 and 1 the absolute values are 1, 0 and 1. The best line is the constant 2/3. The bend left over is 1/3, −2/3, 1/3. Both its sum and its dot product with the inputs are zero. Now use inputs 0, 1 and 2. The old residuals are −2/3, 1/3 and 4/3. The same function no longer has zero mean. On those three inputs the line y = x would be exact.

For a finite list of residuals r, changing the fitted line by d changes squared error by

    ‖r − d‖² − ‖r‖² = ‖d‖² − 2⟨r,d⟩.

On the reference batch the three normal equations make the inner product zero for every affine change. On another batch, a change helps exactly when twice the inner product exceeds the squared magnitude of the change. This says nothing by itself about the next token. [Five Lean statements](Residual.lean) · [Axiom audit](Residual.log). Lean 4.23.0 checked the finite-sum identities, optimality conditional on zero moments and the restoration accounting with warnings treated as errors.

## What the interventions identify

At each checkpoint, switch the full correction off in both blocks. Restore A, then R. Repeat in reverse order. Give each part its average improvement over those two orders. For example, if the four losses for off, A, R and both are 10, 8, 9 and 6, the affine contribution is ((10−8)+(9−6))/2 = 2.5 and the residual contribution is 1.5. They sum to four, the saving from enabling both. Interactions are divided equally. An attribution depends on the chosen reference and cannot identify the effect of retraining.

We also trained separate models. U uses both parts with one shared W. A and R use just one part. D is ordinary dot attention. S subtracts the next plane’s fitted coefficients, wrapping within each head. This checks whether the specific alignment matters, though it need not match the feature magnitude. F refreshes the residual fit using the same first training batch after updates 8, 32 and 128. C subtracts only the initial mean. L reproduces the earlier optimizer with projection gradients included in clipping before resetting the directions. In U, A, R, S, F and C we stop those gradients. All other decoder parameters keep learning. The intervention called A512 is different from the separately trained A.

## Scope and checks

Two blocks, 96 channels, three heads, 16 two-coordinate planes per head. O uses random perpendicular directions and P diagonal directions. Both use 16 paired starts. Each model sees four permutations of 4,096 windows of 150 targets, or 2,457,600 target exposures. The dot replay for the second orientation is identical and contributes no extra independent starts.

All four samples had been examined before. Reuters and BillSum use 512 evaluation windows each from familiar sources. Europe PMC uses 256 windows from six journals. Kubernetes uses 100 windows in 82 groups. For each sample we resampled starts and groups independently in 100,000 paired bootstrap draws, with individual windows as groups on the familiar samples. The 176 comparisons use two-sided 95% percentile intervals adjusted by Bonferroni. Direction also requires 13 of 16 starts agreeing. Six journals and extreme percentiles limit precision.

The transfer rule required R to beat D, A, U and S in both orientations on both external samples. It also required the adjusted lower bounds for D minus R above −5 millinats per target on both familiar samples in both orientations. An exploratory refresh result cannot substitute for that rule.

[Mean loss, perplexity, accuracy, confidence and Brier scores](means.csv) · [All paired tests](gates.csv) · [Trajectory summaries](drift.csv) · [Calculation checks](check_table.py) · [Figures](chart.py). Positive X−Y favors Y. For the switch tests positive means restoring helped. Feature energy and refitting savings divide squared error and its reduction by total squared feature magnitude. Moment is the maximum absolute sample average of a residual times a constant or one coordinate across the layer’s planes, averaged over starts. The probe is fixed at training batch 97, so it becomes familiar during the first epoch.

We verified all 32 result files from 25 HPG L4 allocations totaling 1,119 GPU seconds. The earlier projected control matched training losses, parameter and optimizer hashes and prediction scores. Dot replays matched across orientations. A second calculation reproduced all 224 score rows and 176 paired tests. CPU tests checked score and query-gradient recombination as well as prefix invariance with frozen coefficients.
