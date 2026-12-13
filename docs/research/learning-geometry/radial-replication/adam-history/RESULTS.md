# An early advantage that the shifted control beat

We trained three donors for 32 updates. Each recipient retained identical ordinary model weights and continued ordinary training. Only the two moving averages inside Adam came from a different donor. The shifted donor moved the confidence weights across batch windows, breaking the intended match to the evidence.

![Early loss savings against ordinary history fade. Shifted history starts ahead.](history-curve.png)

The table shows calibrated loss saved by the confidence-weighted donor in millinats per target. Positive favors the confidence-weighted donor. Intervals account for 90 comparisons.

| Update | Scorer | Against ordinary | Against shifted |
|---|---|---:|---:|
| 128 | Dot | 31.73 [24.49, 38.59] | −6.47 [−10.51, −1.06] |
| 128 | Radial | 31.65 [22.79, 41.35] | −6.04 [−9.78, −3.01] |
| 4,096 | Dot | 1.75 [−6.00, 6.90] | −0.82 [−4.12, 4.10] |
| 4,096 | Radial | 2.14 [−6.96, 9.33] | −0.39 [−5.35, 4.90] |

The early comparison with ordinary history replicated for loss and rank. The shifted control won on both measures at 128. The primary test at 4,096 failed for both scorers. The early gain therefore gives no reason to recommend this intervention for final pretraining quality. The experiment leaves open which properties shared by the two weighting schemes explain the early effect.

Six new starts crossed with four new orders on 1,024 previously examined RFC abstracts, each with 150 targets. All arms pay 32 extra donor updates. A standard run could skip this expense. Independent checks matched 720 checkpoints, 90 estimates and 180 interval endpoints across 24 jobs using 9,566 summed L4 seconds. See [design](STATS.md), [scores](scores.csv), [calibration](calibration.csv) and [audit](independent-audit.log).
