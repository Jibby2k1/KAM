# What the trained decoder uses

Split the nine observed symbols into four older readings A, four newer readings B and the last reading c. Hold c and the position fixed. Would the model still make the same prediction if each half contributed independently to the class scores?

For each position and c, draw eight paired histories (a,b) without replacement from separate calibration participants, using seed 1206. The bank stays fixed within that cell. Reconstruct the scores as

    z_add(A,B,c) = average over (a,b) of [z(A,b,c) + z(a,B,c) − z(a,b,c)].

This is a sum of a function of A and a function of B at fixed c and position. For any already additive scores it returns the original vector. A common shift across classes disappears from probabilities. Changing the reference histories can still change the predictions for a general decoder. Splicing may create unusual histories.

## During training

The paired dot models trained with up to nine or 64 symbols. Both see only nine at evaluation. Each cell shows the calibrated loss saved by the intact model relative to its own reconstruction, in millinats per next symbol. Positive favors the intact model. The two conditions share a random initialization and use three paired starts.

| Evaluation | Update 32, short / long | Update 128, short / long |
|---|---:|---:|
| MHEALTH | 13.40 / 9.69 | 22.98 / 13.98 |
| Daily and Sports | 7.95 / 7.92 | 21.10 / 9.83 |
| Phone | 11.99 / 8.53 | 43.57 / 22.61 |

At initialization the calibrated difference was close to zero with the multiplier near its lower limit. At update 128 both external sources passed the positive-gain check for both models, including every paired start and four-way adjusted lower bounds. The long-context model saved **less** against its reconstruction even though its intact calibrated predictions beat the short model by 18.56 and 20.92 millinats on the external sensors. Its intact predictions cost 37.64 more on the phone.

## The cost of moving probability

Before recalibration, take p to be the reconstructed distribution, q the intact one and Δ their difference in logits, intact minus reconstructed. The log gain on target y is exactly

    Δ(y) − average under p of Δ − KL(p ∥ q).

On MHEALTH at update 128 the short decoder directed 216.94 millinats of centered score change toward the observed target and paid 78.24 in divergence, saving 138.70. The long model gained 120.04 and paid 44.68, saving 75.36. Recalibrating the two predictors separately narrows those advantages considerably. These raw terms describe the original logits only.

We used the same previously examined people and targets as the context comparison. Calibration fits a positive multiplier in [0.001,4] and 16 class offsets separately on disjoint people, with equal weight per participant and a 0.00001 squared offset penalty. Calibration examples can also supply references. We averaged within participant and across starts and used 50,000 paired participant bootstrap draws (seed 12060), conditional on fits and calibration. Four primary contrasts use tails of 0.025/4. Absolute errors on selected CPU versus GPU logit checks stayed below 0.000004. Prior calibrated participant losses replayed within 0.000000014 nats.

The original large batch exhausted the laptop GPU allocation. The completed run built batches of 192 histories on the host and read back scores in blocks. Only the completed run contributed results. No checkpoint was selected on evaluation scores.

[Trajectory and decomposition in nats](results.csv) · [Why score changes can hurt](Theory.md) · [Train the additive control directly](README.md)
