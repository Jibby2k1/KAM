# Does seeing three encodings teach the same answer?

**The ordinary query learned a useful approximation near the middle of the training range. It failed the registered test of stable transfer.** Mixed-scale training reduced log loss relative to single-scale training at every new held factor, in both directions and under both optimizers. Yet the predicted probability for the same example still changed too much even between the training scales.

![The unseen interior pair clears the local criterion. The trained pair and every extrapolation pair fail. Paired loss gains remain positive.](multiscale.png)

## The comparison

In the [sealed design](PROTOCOL.md), each observation has independent signs and two independent magnitudes between 0.5 and 1.5. The third input h is a sign. The binary label has log odds xy + 0.6h. Changing units from (x,y) to (sx,y/s) leaves the correct probability unchanged. One arm always sees s=1. The other independently draws s from ½, 1 and 2 per example. The arms have the same latent minibatches, labels, starts and update budget. No extra views, scale tags or prediction averaging. The only models given the product or balanced coordinates are explicit controls.

Two fixed keys turn the query into the predicted log odds q. The raw query is an affine skip plus eight bias-free SiLU units. The projection R = E[q xy] / E[(xy)²] is 1 for the truth and 0 for any affine score. Stability D is the root mean square change in predicted probability between the rescaled and native versions of the same examples. A constant score would get D=0, so both tests matter. [Proof, counterexamples and a scale-dependent bound](INVARIANCE.md)

A pair f always includes both f and 1/f. The same stream must have R in [0.75,1.25] and D at most five probability points in both directions. At least 410 of 512 streams must qualify for each optimizer. We also require native recovery and paired gains of more than 20 millinats over both affine controls at the lower confidence limits. A held pass requires the trained pair to pass too. Counts are empirical. All confirmatory gain intervals use the mean paired difference ±4 standard errors, targeting joint 95% coverage conservatively for 364 comparisons by a t approximation. Only the four new held pairs are tests. At 7× both observed magnitudes miss the entire training support.

## What changed after training longer?

The primary endpoint is 512 batches of 32 labels. The registered extension continues for 1,024 more updates under cosine decay. It changes training time, sample count and step size together. Pairs below show SGD then Adam. The ratio column counts streams that pass the coefficient test in both directions. The joint column adds the probability drift test.

| Pair | 512 ratio | 512 joint | 1,536 ratio | 1,536 joint |
|---|---:|---:|---:|---:|
| 1.5× held inside | 511 / 511 | 482 / 461 | 511 / 512 | 511 / 512 |
| 2× trained | 469 / 379 | 3 / 0 | 510 / 510 | 226 / 2 |
| 2.5× held outside | 58 / 11 | 0 / 0 | 45 / 0 | 0 / 0 |
| 3.5× held outside | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 7× disjoint | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Native recovery passed at both budgets. With the extension, mean R was 1.091 / 1.103 at native scale but 0.865 / 0.836 at s=2. Mean drift at s=2 was 4.93 / 5.81 percentage points, and the per-stream two-direction rule was much harder to satisfy. At the interior pair, single-scale training alone already scored 496 / 508 joint hits after the extension. The local result does not establish that augmentation was necessary.

## Improved predictions can still be unstable

At the 2.5× pair the extension passed the separate augmentation-benefit rule. The weakest of the four lower bounds on loss reduction was 10.06 millinats. The weakest lower bound on drift reduction was 0.68 probability points, above the required 0.5. The native cost stayed below the five-millinat tolerance. No other new pair passed this combination, and none passed at 512. Even on this improved pair, zero mixed streams met the absolute joint criterion. At 7× the primary mixed query still lost to simple dot in both directions on mean loss.

The table gives the s=2.5 direction as an example. Loss is mean log loss above Bayes in millinats per example. ECE uses ten equal-width probability bins. Drift, calibration error and probability RMSE are in percentage points.

| Updates and optimizer | Single loss | Mixed loss | Paired reduction [interval] | Mixed R | Drift | ECE | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512 SGD | 73.07 | 36.80 | 36.27 [23.12,49.41] | .703 | 10.7 | 5.7 | 12.0 |
| 512 Adam | 61.14 | 40.24 | 20.90 [13.91,27.88] | .663 | 11.5 | 6.1 | 12.6 |
| 1,536 SGD | 27.73 | 10.74 | 16.99 [10.91,23.07] | .730 | 7.8 | 3.2 | 6.5 |
| 1,536 Adam | 27.26 | 13.44 | 13.81 [10.06,17.57] | .689 | 8.9 | 3.5 | 7.3 |

At s=2.5 after the extension, mixed simple dot cost 111.84 / 111.85, matched identity 111.85 / 111.85, frozen 58.71 / 38.00, conventional matched MLP 12.84 / 12.32 and supplied product 0.39 / 0.42. Moving the hidden directions beat freezing them across all four held pairs. A gain over the MLP at this near pair failed. On a linear control law, native mixed R stayed within 0.0004 of zero on average at both endpoints.

A descriptive quadratic control with trained directions and no product input had 510 / 510 joint hits at the 2.5× pair after the extension. That observation motivated a separately registered test of an alternative SiLU parameterization. It is outside the primary decision.

## Checks and data

All eight input manifests, receipts and score hashes matched. Independent code regenerated all four paired draw hashes and reproduced the decisions. A NumPy gradient replay at three seed indices per block for both optimizers and arms matched saved query weights within 1.4e−14. Doubling the quadrature order on those paths changed loss by less than 2e−10 millinats and binned calibration by up to 0.27 percentage points. Results concern this synthetic law and the tested factors only.

[Full metrics and standard errors](scores.csv) · [Paired contrasts](gains.csv) · [Joint counts](counts.csv) · [Decisions](decisions.json) · [Figure source](plot.py)

Scores use probabilities on a 0–1 scale and losses in millinats. The last two loss components relate to the native and transformed pair and are blank for the linear law. Gains subtract the mixed query from the named reference. Only single_D uses probability units. Run python plot.py beside the CSVs using NumPy and Matplotlib.
