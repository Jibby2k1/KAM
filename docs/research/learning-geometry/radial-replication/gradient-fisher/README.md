# How much do token probabilities move?

The difference between two first-layer updates moved token probabilities 7.89 times as much as a matched control on the ordinary training path and 6.94 times as much on the reflected path, measured by symmetric KL. The difference was only about one billionth of a nat per target. Including the penalty derivative lowered average prediction loss in five of nine starts on one path and four of nine on the other.

![Movement and direction](sensitivity.png)

## A large ratio on a small scale

Two candidate updates at the first-layer key projection differ by whether the gradient includes the direct contribution from the key length penalty. We measured their effect on token probabilities and repeated the comparison after flipping half the rows of the difference within each head. The sign controls preserve every singular value.

| Output movement per target | Ordinary path | Reflected path |
|---|---:|---:|
| Candidate pair, mean symmetric KL in billionths of a nat | 1.038 | 0.795 |
| Sign controls, same units | 0.131 | 0.106 |
| Candidate pair / control, geometric mean [adjusted interval] | 7.89 [7.00, 9.10] | 6.94 [5.79, 8.80] |
| With / without inherited history, geometric mean [adjusted interval] | 0.994 [0.982, 1.002] | 1.014 [1.003, 1.041] |
| Mean change in raw loss, millionths of a nat | −0.029 | −0.048 |

Each of the nine starts on each path showed greater sensitivity to the candidate difference than to the mean sign control. The comparison with inherited history cleared the test only on the reflected path. Adding history strongly reduced the angle in the [optimizer analysis](../gradient-adam/README.md), yet the effect on output separation was much smaller. The difference in magnitude between these metrics does not imply that optimizer history is irrelevant to learning.

The midpoint Fisher approximation tracked symmetric KL with relative error below 0.000001 in all 2,016 step-level comparisons. That agreement is specific to these small steps. The relative advantage over the sign controls could arise from alignment common to trained gradients. We did not compare against ordinary dot-gradient perturbations here. This supplies no evidence of a unique KAM advantage or a gain on unseen data.

All 18 prior archives replayed byte for byte. Eight jobs used 951 L4 seconds. Independent checks verified 144 distinct control schedules shared across paths, all 2,016 step comparisons, 72 start summaries and four decisions.

## Why measure a distribution?

A model may change its mind about thousands of tokens while assigning almost the same probability to the actual next token. It may also just add the same number to every score. In that case the probabilities do not move at all. These possibilities require different measurements.

For a single target let p and q denote the two softmax distributions and let d be the second logit vector minus the first. The average of the two directional KL divergences equals half the dot product of q − p with d. This measures movement. The change in prediction loss is the log of the first target probability divided by the second. Only this second measurement uses the true next token.

Half the variance of d under the model at the midpoint of the two weight matrices estimates local movement. It gives more weight to changes in scores for plausible tokens. This is a Fisher approximation. The [Lean derivation](proof/README.md) verifies exact identities for KL, variance and loss under the stated assumptions. Agreement at finite step size is empirical.

## Which alternatives did we compare?

Each replay holds the model fixed after an observed update, except for the first key projection weight matrix. The two candidates come from the same prior state. One candidate includes the derivative of the key length penalty and the other omits it. We make that comparison both on the ordinary training path and on the path reached by reversing the component along the key during training. Both candidate derivatives are measured before reflection.

* F uses the actual finite-precision candidate weights from the [AdamW study](../gradient-adam/README.md).
* S changes the signs of 32 of the 64 rows per head in the difference between those weights. We average four independently drawn controls per step. If D is the difference and Q is a diagonal sign matrix, (QD)ᵀ(QD) = DᵀD. This preserves every singular value and the size of every entry. It changes orientation in the learned output coordinates of the projection.
* V uses the difference after adaptive scaling without inherited momentum. W includes inherited momentum and weight decay. Both differences are centered on the same F midpoint, with arithmetic applied as in the original step before converting to double precision for evaluation.

## Evidence and limits

The [protocol](PLAN.md) fixes nine starts per path, updates 1568 through 2048 every 32 steps and the same first 16 development windows at every step. That is 2,400 target positions reused throughout. We used uncalibrated logits. Each step included seven comparisons. The bootstrap resamples nine paired starts with replacement 200,000 times and applies Bonferroni adjustment across four log ratios. Decisions require eight agreeing starts and exclusion of zero on the log scale. Ratios are geometric means of per-start ratios. Uncertainty excludes sampling new sources or target positions.

The tests ask whether the probabilities moved, and cannot establish that a new optimizer improves predictions. The signed loss changes are descriptive. This panel previously informed calibration and supplies no independent transfer evidence.

[Step measurements](effects.csv) · [Per-start scores](scores.csv) · [Log ratios](tests.csv) · [Instrumentation](functional.py) · [Audit](verify.log)

Plotting uses the aggregate tables. Training and full replay require the archived inputs and prior arrays, excluded from the public release.
