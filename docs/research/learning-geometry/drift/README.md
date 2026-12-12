# A fixed hidden shift helps predict the group but hurts word choice

Membership teaching changes the teacher's probability of a remembered token while keeping its word probabilities within each group proportional to the native model. After 32 updates, the student also changes word preferences within groups. The main source of that cost in the four fitted directions is a shift shared by all prefixes. Removing it sacrifices most of the group benefit.

![Energy and prediction effects](drift.png)

Three paired fits used 31,081 training targets each. Evaluation reuses previously opened panels. The intervals below are central 95% bootstrap intervals over 64 Web hosts or 44 APNIC and 31 DataCite dates, paired across seeds and conditions, weighted by resampled target counts (24,000 PCG64 draws with seed 731959 per panel). They condition on the three fits and have no multiplicity adjustment. The 53,999 Web, 68,510 APNIC and 36,896 DataCite targets are counted once per fit.

## What moved

For each seed take the four leading uncentered directions of the final normalized membership minus self hidden state on 109,449 masked fit positions. Split the projected displacement into its fit mean and the remainder. On Web these account for 48.23% and 24.83% of full squared movement with a −0.28 percentage point cross term. The first uncentered direction alone captures 53.89%. The leading direction after centering inside the four captures 10.65%. These alternative projections overlap.

Under the same self vocabulary map, adding the mean costs 3.059 millinats per target within groups versus 1.037 for the remainder. Their difference is 2.022 [1.797, 2.251]. Restoring the mean saves 3.093 versus 1.074, a difference of 2.019 [1.794, 2.247]. The mean beats the average of both signs of an equal-length coordinate permutation by 3.055 [2.783, 3.334] on addition and 3.097 [2.826, 3.374] on restoration. One fixed permutation per seed only tests that control. All four contrasts are positive on both publishers and at Web step 8. The registered constant-dominance criterion passes. Nonlinear scores need not add across separate interventions.

A least-squares scalar on row-centered self logits captures 48.91% of squared hidden-induced logit change on Web. Removing this scale component leaves 3.647 of 4.406 conditional millinats. Both scale-sufficiency criteria fail. This tests a particular fit-only temperature.

## Can one student keep the gain?

Positive group gain means lower group loss. Positive cost means higher loss. All changes are millinats per target against self. The last column is absolute Web loss in nats.

| Web at 32 | Group gain | Conditional cost | Total cost | NLL |
|---|---:|---:|---:|---:|
| Self | 0 | 0 | 0 | 3.577923 |
| Membership | 3.403 | 4.506 | 1.102 | 3.579025 |
| Subtract fixed mean | 0.773 | 1.410 | 0.637 | 3.578560 |
| Subtract predicted remainder | 2.754 | 3.472 | 0.718 | 3.578641 |
| Subtract affine estimate | 0.111 | 0.409 | 0.298 | 3.578221 |
| Subtract true projection, two models | 0.112 | 0.367 | 0.255 | 3.578178 |
| Temperature on membership toward self | 1.075 | 3.697 | 2.622 | 3.580545 |
| Self sharpened toward hidden-only logits | 2.256 | 0.851 | −1.405 | 3.576518 |

Both models are used to fit the corrections without target identities. For affine subtraction, regress the four centered displacement coordinates on centered membership states with a ridge of 0.0001 times the mean covariance diagonal. Freeze coefficients, means and basis. Inference uses the membership model alone with its own head. The oracle needs both states on each prefix.

Affine subtraction saves 0.804 [0.523, 1.085] against membership but costs 0.298 [0.255, 0.342] against self. It also costs 0.329 on APNIC and 0.215 on DataCite against self. No correction clears the screen of beating both models while retaining half of membership's group gain. Sharpening self alone helps Web and APNIC but costs 0.178 on DataCite. The step 8 Web membership cost is only 0.066.

By the [score identity](identity.md), conditional alignment for membership is −4.330 and movement KL is 0.176. The fixed addition alone has alignment −2.967 and KL 0.092. The direction of change accounts for most damage. The largest numerical check error across all forecasts is below 2 × 10⁻¹⁵ nats. The study locates an effect in the forward computation. It does not identify why the optimizer learned this shift or establish generalization.

[Aggregate results](scores.json) give all estimates by panel, age and seed. Arm fields loss, event and conditional are costs vs self, suffix vs_M compares against membership, absolute_nats gives raw scores, and align and kl use gain convention. Effects measure addition damage and restoration savings. Energy uses pooled sums across fits. Run plot.py with Matplotlib and NumPy to regenerate the figure.
