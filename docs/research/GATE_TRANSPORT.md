# A useful computation can travel while its fitted gate fails

[Checkpoint study](GATE_LEARNING.md) · [Full grid and controls](TRANSPORT.json) · [Reproduce the plot](plot_transport.py) · [Vector figure](transport.pdf) · [Coordinate theorem](CUE_TRANSPORT.md)

**The six learned weights still helped on the earlier decoder. But the old gate read the new features on the wrong scale.** Updating just the feature means and scales removed most of the loss from reusing the old gate. Predicting its old scores from the new inputs removed more. Both missed our criterion for replacing a supervised refit.

![Three grids cross the age of the decoder and the age of six weights. Below, changing the scaling alone recovers much more than changing just the coefficients.](transport.png)

## What does the intervention isolate?

A gate combines the decoder's next-token distribution with edited votes from memory. Six other weights alter a distribution used to compute **two inputs** to this gate, its entropy and its disagreement with the decoder inside memory. We independently chose the ages of the decoder, the six weights and the gate. Each age is measured in additional updates after step 8,704. Zero is an already trained decoder. The six weights start at zero.

Within each row of a grid the decoder, vote probabilities, gate offset, prefixes and labels stay fixed. Each column supplies the six weights from another checkpoint. We train the gate again on the same 109,449 positions from 128 hosts, then calibrate on 57,173 positions from 64 other hosts. Each of the 48 gate fits used five starts. We verified saved model and optimizer states, replayed input features with placeholder labels, and reproduced the original diagonal and zero-weight controls. All 240 starts met the numerical checks. These are local optimization checks.

Read the last column. Moving the final six weights to the **starting** decoder, then refitting, saved 9.218, 8.104 and 9.396 millinats per token on Web, APNIC and DataCite relative to leaving those six weights at zero. On the final decoder the corresponding savings were 8.802, 7.422 and 8.453. The paired changes were −0.416 [−0.658, −0.184], −0.682 [−0.939, −0.444] and −0.943 [−1.291, −0.616]. A large part of the improvement is therefore available on a fixed earlier decoder. Moving later information backward in time is a retrospective intervention.

## Why did the old gate fail?

Now place the **starting** gate on the **final** inputs. Loss above the refitted gate is in millinats per total prediction. Lower is better.

| Intervention | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Keep the old weights and standardization | 89.584 | 89.235 | 74.088 |
| Change only the weights | 34.133 | 26.451 | 14.944 |
| Change only standardization | 7.452 | 7.942 | 5.446 |
| Update standardization for just the two summaries | 9.632 | 9.499 | 6.161 |
| Map just their contribution | 2.374 | 2.073 | 4.197 |
| Map the entire old score | 1.417 | 1.076 | 1.258 |
| Supervised refit | 0 | 0 | 0 |

Updating standardization while keeping weights fixed changes the predictor. A pure change of units also transforms the coefficients and intercept. That conversion reproduced the old function within $7.2\times10^{-15}$ in the numerical check. [Derive the signed residual and the sharp log-score bound](CUE_TRANSPORT.md).

The two changes interact. On Web, updating just the weights recovers 55.451 and changing just the standardization recovers 82.132. Their sum exceeds the joint 89.584. Averaging the two orders assigns 58.133 of the joint gain to scaling and 31.451 to weights. These depend on the chosen interventions.

For the last two corrections we used minimum-norm least squares to predict the previous score **before clipping** from the new features on paired training prefixes. The previous model had been trained with labels. The correction used no target labels. We compared each change with a symmetric sign control of the same absolute final logit displacement, averaging the scores of the directed and reflected changes. Reflection can leave the feasible range, so it only tests direction. The full map beat that control on each panel.

The remaining full-map loss was 1.417 [0.864, 1.983], 1.076 [0.509, 1.664] and 1.258 [0.688, 1.865]. Every upper endpoint exceeds the one-millinat limit. We also required every individual seed to be below one on every source. **Keep the supervised refit as the reference.**

## Evidence boundary

All three panels had been used before. The estimates condition on seeds 1101–1103. We took 24,000 paired draws per panel with PCG64 seed 731954, resampling 64 FineWeb-Edu hosts, 44 APNIC dates or 31 DataCite dates with recomputed denominators. Intervals are descriptive central 95% intervals. These panels contain 53,999, 68,510 and 36,896 targets per seed. The continuation reused many training windows, as detailed in the [exposure audit](GATE_LEARNING.md#what-changes-during-learning).

The mapping uses paired prefixes to predict a score. [Does weighting by Fisher information better preserve the resulting forecast?](FISHER_FORECAST.md)
