# Is sensitivity specific to radial attention?

Both decoders moved token probabilities much more than controls of the same size. On five text sources the sensitivity ratio was 15.38 for dot and 12.22 for radial. The paired comparison did not establish a difference. With changes sized on separate calibration windows, adjusting confidence saved 18.12 micronats per target in the radial model versus 0.87 for its first-layer key update. Confidence adjustment left every token ranking unchanged.

![Paired starts and sensitivity](comparison.png)

## A sensitivity result shared by both models

The original measurement concerned the direct contribution of a key length penalty. Dot attention has no such term. For an architecture comparison we measured the contribution of the current gradient to the same first-layer key matrix in each decoder. We kept the penalty-only analysis separate.

| Ratio of original movement to sign controls | Development windows | Five text sources |
|---|---:|---:|
| Dot | 9.25 [7.26, 12.44] | 15.38 [11.09, 25.14] |
| Radial | 7.29 [4.69, 10.40] | 12.22 [6.76, 19.50] |
| Penalty only | 7.89 [6.86, 9.36] | 11.32 [7.09, 17.24] |
| Radial ratio / dot ratio | 0.79 [0.50, 1.21] | 0.79 [0.35, 1.66] |

All nine starts in each condition showed sensitivity above the sign controls on both panels. The direct architecture ratios span one. The point estimates do not prove dot superiority or equivalence. The penalty-only result reproduces the earlier 7.89 ratio on the same development data with the current family of tests.

## A change can move predictions in the wrong direction

![Matched calibration and realized cost](budget.png)

After matching movement on separate calibration inputs, the radial update saved 0.875 micronats per target [0.106, 1.742] on the five-source panel. Only seven of nine starts improved. It missed the registered eight-start criterion even though the adjusted interval excluded zero. The paired radial saving over dot was 0.540 [−0.615, 1.582] there and 0.108 [−0.233, 0.525] on development windows. Neither predictive comparison passed.

Temperature scaling saved an additional 17.25 [16.48, 18.09] micronats over the radial step on the five sources and 9.05 [8.23, 9.84] on development windows. All nine starts agreed on both panels. The calibrated mean log rank changes on the five sources were −0.99 millionths for dot, −4.12 millionths for radial and zero for temperature. The rank measurements are descriptive.

**Matching held on calibration text only.** The largest relative KL error across 2,592 calibration checks was 0.00054% or less. On the five sources the measured mean costs were 5.72 times the calibration target for dot, 9.03 times for radial and 1.01 times for radial temperature. The local steps are tiny. One micronat is a millionth of a nat. These measurements do not establish the value of applying the same change throughout training.

### Could choosing the direction explain the temperature result?

The registered temperature control chose its sign from calibration loss. In a [post hoc check](orientation.csv) we also let the key update choose its sign. On the five sources the radial update then cost 0.22 micronats on average. Even choosing the better endpoint at every sampled step using evaluation labels could save at most 2.68 micronats for this pair, versus 18.12 for the calibration-selected temperature change. This bound follows by taking the absolute loss difference at each step. It applies only to the two fixed endpoints, with their respective midpoints and step sizes. It says nothing about another direction, a new training trajectory or larger changes.

Eight L4 jobs used 1,921 GPU seconds. All 18 training replays, original scores, the prior penalty-only measurements, 405 per-start summaries, 45 means and 18 decisions passed the independent audit.

## The question behind the control

If two changes to a key projection have the same singular values, will the next-token distribution move by the same amount? Take the two logits of a binary classifier. Adding (1, 1) leaves the odds unchanged. Flipping the second sign gives (1, −1), which multiplies the odds of the first class by e². Both changes have length √2.

We tested the same idea in a small decoder. At each step we compared the actual first-layer key projection with a copy omitting the current gradient from the AdamW first moment. Both keep the actual second moment, prior history, decay and clipping multiplier. This makes the contrast available in both dot and radial attention. We also repeated the [earlier penalty-only comparison](../gradient-fisher/README.md) inside the radial model. It measures just the direct key length derivative, including its effect on adaptive scaling.

### Two comparisons at different scales

1. **Sensitivity at the original scale.** Keep each pair's midpoint fixed. Flip 32 of 64 rows in the difference per head. Compare the original symmetric KL with the average of four such controls. The [Lean derivation](proof/README.md) shows why the column inner products stay fixed. Balanced sign products average −1/63 for distinct rows within a head. As a result this control can suppress any coherent response, including one learned by ordinary dot attention. Four draws approximate the permutation average.
2. **Prediction after calibration.** Scale each direction separately to target half the midpoint Fisher variance of 10⁻⁹ nats on 16 separate calibration windows. This rescaling changes the singular values. Measure actual symmetric KL, mean log rank and raw loss on the evaluation windows. A temperature control changes confidence without changing token order. Its sign alone was selected by calibration loss. Evaluation costs can differ because calibration and evaluation text differ.

### What the numbers cover

The 192-wide two-layer decoders share nine starts, input order and training objective. Cross-fitted count guidance ends after update 1,024 of 2,048. Each fit contributes 16 probes, every 32 steps from 1,568 to 2,048. One evaluation panel repeatedly uses 16 development windows (2,400 target positions). The other uses eight windows each from wire, reviews, XSum, arXiv and C4 (6,000 positions). The two panels were already open. Distinct token windows do not certify independent source documents.

The [protocol](PLAN.md) requires agreement on both panels, at least eight favorable paired starts and exclusion of zero by Bonferroni-adjusted intervals across 18 tests. We resampled the nine starts 200,000 times, keeping all probes for each start together. Ratios are geometric means of per-start ratios. In the CSV, positive log ratios indicate increased sensitivity. Negative loss changes favor including the gradient. The decision column encodes the sign, with win for a resolved positive contrast and loss for a resolved negative contrast. Uncertainty covers starts for this data order. It excludes new evaluation samples.

[Per-start measurements](scores.csv) · [Means](means.csv) · [Paired tests](tests.csv) · [Probe code](compare.py) · [Independent audit](verify.log)

Plotting uses the tables. Full replay requires the original model inputs and receipt archives, which are excluded from this aggregate release.
