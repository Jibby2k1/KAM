# A sensitive direction is not necessarily a useful one

Do small nonlinear corrections disappear inside attention? On two previously studied projects, restoring a learned correction changed output probabilities **more** than rotating it to a different direction of the same length. It changed the most likely next token at 1.3–3.1% of positions. None of the four comparisons showed a clear reduction in prediction loss.

![Movement through the second attention layer and held loss](path.png)

## The experiment

We froze two-block dot decoders with 635,742 parameters, three attention heads and 32 coordinates per head. Each had an early affine training history and specialized in Reuters or BillSum. At the second layer we trained a linear query correction alongside a piecewise-linear spline or quadratic product with learned projections. Together they add 3,072 trainable weights. Each fit used 32 joint AdamW steps on 128 mixed windows of 150 supervised targets each. We used three paired starts and two versions of the unlabeled projection bank, giving 24 fitted models. The separate projection experiment below explains why we tested the entire correction.

For each model, fit a matrix plus bias per head predicting the whole query update from the original query on Swift Evolution proposals, and substitute it when scoring Julia blog posts. Reverse the roles for Swift scoring. This approximation can have higher rank than the trained branches. We scored every position from the same saved weights. No evaluation-project labels entered calibration.

Let r be the difference between the trained update and this affine prediction. Restoring r gives the trained function. We also subtracted r, rotated it by 90 degrees in adjacent coordinate pairs and applied four fixed random orthogonal rotations per head. These changes preserve each vector's length. All retain the original keys, values and causal mask. Every original, affine, reflected and adjacent-rotation loss was reproduced within 1e−10 nats per window average.

## Follow a prediction

With a query correction r, the score change for an allowed key k is r · k / √32. A common shift disappears in softmax. We therefore measure the variance of the changes over allowed keys. Weighting by the original attention probabilities instead gives the local Fisher quadratic. If a perturbation of the same length points along a uniformly chosen coordinate axis, its mean variance is

    ‖r‖² / 32² × (mean ‖k‖² − ‖mean k‖²).

One factor of 32 comes from averaging over axes and one from squaring the attention scale. The [Lean identities](Sensitivity.lean) verify centering, scaling and summation over axes for finite weighted moments. The [axiom audit](Sensitivity.log) uses only standard axioms. The measured Fisher quadratic was 2.26–3.17 times that reference. For the finite change we directly measured KL divergence from the affine forecast to the edited one. We use the same direction for attention and for output KL.

A large output change costs probability mass. Let d be the change in final logits and p the original distribution. The exact loss saved for true target y is

    d[y] − mean under p of d − KL(p || edited forecast).

See the [derivation and proof](../score-geometry/). The first two terms together measure movement toward the observed token. All rows below are millinats per target. Positive saving means lower loss.

| Start → test | Relative target movement | KL cost | Saving vs affine | Adjusted 95% interval |
|---|---:|---:|---:|---:|
| Reuters → Swift | +0.586 | 0.730 | −0.143 | [−1.060, +0.784] |
| BillSum → Swift | +0.235 | 0.161 | +0.074 | [−0.268, +0.407] |
| Reuters → Julia | −0.147 | 1.148 | −1.295 | [−4.753, +0.796] |
| BillSum → Julia | +0.702 | 0.254 | +0.447 | [−0.341, +1.206] |

Rounding is independent. The learned direction exceeded the mean of four fixed rotations on all six primary movement measures in all four comparisons. These measures were score variance, attention KL, retrieved-value displacement, displacement after the feedforward sublayer, output KL and output total variation. The two vector displacements use squared Euclidean norms. The intervals for savings relative to affine, reflected and random controls all included zero. This leaves smaller gains and losses unresolved.

## Why the whole function matters

![Training and projection crossed in the 90-fit bank study](banks.png)

We also ran a separate 90-fit comparison, including the models above. The bank is an unlabeled collection of 64 Reuters and BillSum passages used to remove the best affine prediction of the nonlinear features and set their scale. We collapsed whitespace and lowercased ASCII in one version. We matched each passage's number of input positions across versions, totaling 6,937. The bytes covered can differ after retokenization. The 19,200 supervised targets per fit and evaluation inputs stayed fixed.

An affine fit on the evaluation queries themselves explained 29.7% of the nonlinear branch's squared update length with the original bank, versus 8.9% when the edited bank was used for both training and deployment. Using the edited bank only at deployment yielded 8.6%. The corresponding fractions for the entire query update were 88.7%, 84.0% and 87.8%. This same-panel measure describes geometry. The causal replacement above uses a different project to avoid fitting on the evaluation queries.

There is a simple reason to be cautious. For raw feature f, original and edited affine fits a and b, and nonzero scales s and t,

    (f − a) / s = (t / s) × (f − b) / t + (b − a) / s.

A change of scale and a compensating affine term restore the original feature. [Lean proof](restore.lean) · [Audit](restore.log). This requires allowing the compensating term. It does not guarantee that the existing low-rank branch can absorb it. All 48 numerical swaps with compensation restored window-average losses within 1.49 × 10⁻⁷ nats per target. None of the eight matched bank changes gave a clear prediction improvement.

## Scope and data

Swift has 128 windows in 69 document groups and Julia 56 in 35, each with 150 scored targets. We used 50,000 paired draws over starts and groups, averaging spline/product and bank conditions within each start for the path study. We adjusted percentile intervals separately across 40 primary path contrasts, 116 bank contrasts and 48 bank mechanism contrasts. Calibration projects, rotations and fits are conditioned on. Three starts limit inference. These are small frozen-decoder diagnostics on opened text. They do not establish equivalence, a pretraining gain or a result for arbitrary domains.

[Path means](path.csv) · [Paired contrasts](tests.csv) · [Per-head summaries](heads.csv) · [Position summaries](positions.csv) · [Bank scores and perplexities](scores.csv) · [Bank contrasts](primary.csv) · [Geometry intervals](geometry.csv) · [Interactive walkthrough](https://www.raulv.dev/KAM/results.html#query-path)

Bank labels OS and OP indicate projected spline and product. RL is a matched linear second branch. N and B mean matched original and edited, W and L isolate whitespace and lowercase, F uses the full original bank, and H reweights original positions to match six visible token classes. In the path summaries, query, value, projection, feedforward and norm are mean squared movements, score and fisher are variances, KL and loss are in nats, and total variation, flips and accuracy are fractions. Head indices and 30-position bins start at zero.

## A stronger control changes the interpretation

An exploratory follow-up replaced each residual direction while keeping its length for the current position and head. We sampled Gaussian directions in the learned eight-dimensional output span, sampled Gaussian coefficients and applied the learned output matrix before normalizing, or borrowed a residual direction from the same position in a random window of the other project. The donor uses the same fitted affine replacement as the target. Each comparison uses fixed draws. Score intervals condition on the donors and draws, with 60 simultaneous comparisons.

| Start → test | Random rotation | Uniform in span | Through learned matrix | Other project |
|---|---:|---:|---:|---:|
| Reuters → Swift | 4.77× | 2.11× | 1.13× | 1.10× |
| BillSum → Swift | 2.87× | 1.50× | 1.08× | 1.06× |
| Reuters → Julia | 5.49× | 2.32× | 1.14× | 1.13× |
| BillSum → Julia | 3.04× | 1.56× | 1.12× | 1.08× |

Each entry is the ratio of mean output KL for the learned residual to that for the control. The learned matrix itself concentrates movement along sensitive directions. The original direction raised attention KL over borrowed directions in all four comparisons. Only one adjusted output KL interval for the difference excluded zero. No loss comparison with borrowed directions excluded zero. Because we supply the true residual length to each control, these experiments cannot rule out useful context information in that length.

[Control means](controls.csv) · [Direction contrasts](direction.csv). Tests concern paired differences. The ratios summarize size and have no separate uncertainty claim.
