# A history can be disruptive to swap and nearly useless to keep

Take the same wearer and position. Match the last three symbols exactly. For these histories, swapping the model's predictions hurt by about **23 millinats** on each sensor. Giving each member the same average score vector instead cost **less than one millinat**. The second difference was unresolved on both datasets.

![Cost of swapping individual histories compared with substituting the mean score for matched groups](history.png)

The left-to-right comparison uses the same examples at all depths. Each example has at least one partner matching the latest three symbols in addition to wearer and prediction step. This left 54,741 of 89,584 HAR70+ targets and 76,814 of 135,168 MotionSense targets. The results concern repeated contexts, which can be much easier to forecast.

| Recent readings fixed | HAR70+ loss from pooling | MotionSense loss from pooling |
|---|---:|---:|
| One | 31.53 | 33.95 |
| Two | 3.99 [0.10, 7.75] | 2.75 [−1.93, 7.11] |
| Three | 0.89 [−1.67, 3.43] | 0.55 [−2.65, 3.71] |

Loss differences use millinats per prediction. None of the four primary comparisons met the five-millinat threshold, positive effect in each start and simultaneous positive lower bounds. Intervals use 50,000 paired wearer draws with Bonferroni adjustment for four comparisons, seed 1806, with three starts fixed. These are exploratory analyses on two previously opened datasets.

## Why the answers differ

Suppose a group contains n forecasts. Average each class's scores across the group and normalize once to obtain p. Each individual forecast q uses a score difference Δ relative to that shared vector. Write A for the mean Δ on observed classes. The other classes' changes average to zero coordinate by coordinate. The group-average improvement from keeping the original history is therefore

    A − average KL(p ∥ q).

When we swap forecasts uniformly among different members, every forecast is used equally often in expectation. Their normalization terms cancel on average. The cost of the swap is n/(n−1) times A. A swap keeps all the variation between forecasts, including its cost. Pooling removes that variation. On MotionSense with three readings fixed, the average alignment was 13.83 and the divergence cost was 13.27 millinats. Almost all the apparent benefit disappeared after accounting for that cost.

These means include each example's own scores. This is a diagnostic using other held-out histories. It cannot stand in for a deployable shorter-context model. The set with matches also matters. On the larger set, treating singletons as unchanged, sharing at two readings cost 10.58 on HAR70+ and 8.80 on MotionSense. Comparisons at different depths then involve different coverage.

[Full data, coverage and same-example estimates](results.csv). Scores reproduced earlier participant losses within 0.000000000001 nats. Explicit pairings in sampled groups agreed with the analytic permutation mean.
