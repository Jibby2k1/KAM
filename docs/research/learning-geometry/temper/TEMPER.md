# Limited transfer without supplying a product

**The revised query passed at unseen factors 1.4 and 2.4 and their reciprocals after 1,536 updates.** At 512 updates it failed the training-scale stability requirement and therefore every transfer test. Neither budget passed at 3.25 or 7.5. The new training rule and schedule matter. At 2.4, mixing scales clearly reduced drift, but its loss advantage over the same revised query trained at one scale did not clear the registered uncertainty threshold.

![Stable stream counts at both budgets and paired loss and drift reductions at 2.4](temper.png)

## Why change the training rule?

A prior three-scale test of the ordinary SiLU query failed stable transfer. Its raw quadratic control was more stable. That finding motivated this [separately registered follow-up](PROTOCOL.md) with [base methods](BASE.md), fresh seeds and four new held pairs. The first finding remains unchanged. This is a test of a specific prior favoring quadratic responses. The model has no predefined input pairing, product feature, scale indicator or test-time averaging.

The known log odds are xy + 0.6h. Draw independent signs, independent first two magnitudes uniform on [0.5,1.5] and h of magnitude one. Each latent example keeps the same binary label under (sx,y/s,h). One arm trains at s=1, the other randomly samples s from ½, 1 and 2 once per example. They share initialization, minibatches, labels and number of updates. Both use batches of 32 with SGD 0.4 or Adam 0.04 for 512 steps. Both then continue with 1,024 further updates under cosine decay. The extension changes compute, sample count and learning rate together.

Two fixed keys turn the residual scalar query into predicted log odds. As before, it has 36 parameters including an affine skip and eight bias-free hidden units. While training, replace each hidden response by

$$
\phi_c(z)=\frac{\mathrm{SiLU}(cz)-cz/2}{c^2}
=\frac{z}{2c}\tanh(cz/2),\qquad c=1/4.
$$

This keeps the leading term z²/4 and reduces the first nonquadratic correction by a factor of 16 compared to centering alone. Each unit learns its own direction u and output coefficient v. For ordinary SiLU inference use direction cu, readout v/c², and subtract vu/(2c) from the skip slopes for each unit. Expanding the sum proves equality. We checked the conversion on the evaluation grid at every saved step. The score class is unchanged, but the optimizer sees different coordinates and the effective initial directions are smaller.

![Mean learned score slices along reciprocal rescaling paths](surfaces.png)

These slices hold h and the original x at +1. Mean scores can hide substantial variation between runs. The tests below use each stream separately and integrate over both signs and magnitudes.

## What passed?

For every pair f, a stream must recover the interaction in **both** directions, f and 1/f. We require R = E[xy q]/E[(xy)²] within [0.75,1.25] and D, the RMS probability change from native on identical examples, at most 0.05. Each optimizer must reach 410 of 512 streams, with a native recovery check and lower paired loss gains above 20 millinats against both dot controls in both directions. The trained pair must pass before any held transfer counts. Counts are empirical. The table lists SGD / Adam joint hits for the revised query.

| Factor and reciprocal | Mixed 512 | Single 1,536 | Mixed 1,536 | Extended mixed decision |
|---|---:|---:|---:|---|
| 1.4 held inside | 507 / 498 | 505 / 509 | 510 / 511 | Pass |
| 2 trained endpoints | 289 / 248 | 499 / 483 | 510 / 511 | Pass |
| 2.4 held outside | 110 / 83 | 422 / 368 | 510 / 511 | Pass |
| 3.25 held outside | 13 / 5 | 171 / 127 | 412 / 376 | Fail under Adam |
| 7.5 disjoint | 0 / 0 | 0 / 0 | 0 / 0 | Fail under both |

At 3.25 the interaction alone passed for 510 / 511 mixed streams after the extension. Too many predictions still changed under rescaling. At 7.5 no stream recovered the interaction, and mean mixed loss exceeded simple dot in both directions. A factor of 2.4 is outside the range of training factors, yet some observed input pairs overlap training support. Only the 7.5 pair is fully disjoint. No claim extends to all scales.

## Did augmentation itself help?

At 2.4, the two-direction joint count rose by 88 SGD streams and 143 Adam streams. In a [descriptive paired check](paired_diagnostic.json), all single-scale passes remained passes. But count changes alone cannot satisfy the separate attribution criterion. That requires paired lower bounds above 1 millinat for loss reductions and 0.5 percentage points for drift reductions in **every** direction and optimizer, plus a native loss cost below five millinats. Intervals are mean differences ±4 paired standard errors, conservative for a 95% family target under a t approximation over 520 contrasts within this study.

| 1,536 updates | Single excess | Mixed excess | Gain [interval] in millinats | Drift reduction [interval] in points |
|---|---:|---:|---:|---:|
| SGD 2.4 | 8.40 | 1.60 | 6.80 [−0.31,13.90] | 1.42 [0.86,1.99] |
| SGD 1/2.4 | 8.24 | 1.69 | 6.55 [−0.21,13.31] | 1.37 [0.82,1.92] |
| Adam 2.4 | 6.78 | 1.67 | 5.12 [0.14,10.09] | 1.41 [0.97,1.85] |
| Adam 1/2.4 | 7.13 | 1.67 | 5.46 [0.03,10.90] | 1.46 [1.00,1.93] |

All four drift gains cleared the threshold. None of the loss gains did. Large positive outliers make the means imprecise. For example at 2.4 the median SGD loss gain was 1.06 millinats while the maximum was 452.03. No streams were dropped. The t intervals are approximate, particularly in these skewed distributions. The only new pair satisfying the full augmentation-benefit rule was 7.5 after the extension, where absolute transfer failed. **No held pair passed both transfer and the full attribution rule.**

## Matched controls at 2.4

Mixed training, 1,536 updates. Loss above the true conditional law in millinats at s=2.4. Counts apply to both directions jointly.

| Model | SGD loss | Adam loss | Joint hits SGD / Adam |
|---|---:|---:|---:|
| Revised SiLU | 1.60 | 1.67 | 510 / 511 |
| Ordinary SiLU | 9.71 | 11.84 | 0 / 0 |
| Centering alone | 8.47 | 9.27 | 0 / 0 |
| Frozen revised directions | 47.39 | 13.40 | 38 / 320 |
| Matched conventional MLP | 11.02 | 10.38 | 0 / 1 |
| Matched identity | 111.83 | 111.83 | 0 / 0 |
| Simple dot | 111.81 | 111.83 | 0 / 0 |
| Learned quadratic | 1.49 | 1.46 | 510 / 511 |
| Supplied product | 0.38 | 0.41 | 512 / 512 |

At this pair the revised query cleared the one-millinat superiority rule against ordinary SiLU, centering alone, the MLP and frozen revised features. It did not beat the quadratic or supplied product. At s=2.4 the revised mixed query had R of 0.966 / 0.958, drift 1.75 / 1.95 points, ten-bin calibration error 1.10 / 1.22 points and probability RMSE 2.07 / 2.25 points. Mean native R on the non-invariant linear control was within 0.0006 of zero for both optimizers. These are synthetic two-key results. An ordinary residual MLP can implement the query.

All eight jobs and sealed inputs were reconciled. Independent code regenerated draw digests and decisions, and a NumPy gradient replay at three stream indices per block, optimizer and arm reproduced weights within 3.7e−14. Doubling the quadrature order on those replays changed loss by less than 4e−8 millinats and binned calibration by up to 0.32 points.

[Metrics and standard errors](scores.csv) · [Gains and intervals](gains.csv) · [Joint counts](counts.csv) · [Decisions](decisions.json) · [Figure code](plot.py) · [Surface code](surface.py) · [Mean surfaces](mean_grids.npz)

The CSVs use unit probabilities, and losses in millinats. Gains use reference minus mixed revised candidate. The paired diagnostic labels 5 and 6 denote 2.4 and its inverse. Its quantiles use 0, 10, 50, 90, 99 and 100 percent. Transition rows give single fail/pass, columns mixed fail/pass. Run the figure scripts with NumPy and Matplotlib in the aggregate folder.
