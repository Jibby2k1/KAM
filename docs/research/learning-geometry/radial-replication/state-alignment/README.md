# Closer states, different answers

A fitted rotation or reflection reduced first-layer state error in all 96 paired fits. Mean squared error fell by 21–26% across settings. None of the four settings passed the test for improved prediction transfer. In an exploratory check, alignment helped one reader and hurt the other in 95 of 96 pairs. These fits reuse the same 1,024 PNNL reports, starts and training orders.

## What the swap measures

The models have two layers. CC always clamps the current-token weight. CS permits a signed weight in the second layer during training. Both clamp at evaluation. Match the first-layer states from 512 development windows to fit an orthogonal matrix Q. Evaluate the state error on another 512 windows. Then use the fitted Q to insert CC states into CS and its transpose for the reverse direction. Neither reader is retrained. Each has a fixed original calibration.

## Prespecified comparison

| Width and scorer | State MSE reduction | Aligned insertion gain over own | Alignment vs direct insertion | Alignment vs direct removal |
|---|---:|---:|---:|---:|
| 192 dot | 25.5% | +0.212 | −1.504 | +1.813 |
| 192 radial | 25.9% | −0.102 | −1.138 | +1.385 |
| 384 dot | 21.4% | +0.553 | +0.169 | −0.180 |
| 384 radial | 21.6% | +0.169 | +0.471 | −0.495 |

MSE reductions are ratios of means. Prediction columns are loss saved in millinats per target on 153,600 positions per fit. Insertion uses the CC reader, removal the CS reader. Each row averages six initializations crossed with four orders.

![State error and reader loss](alignment.png)

For width-192 dot, direct insertion saved 1.716 millinats over the original CC states. After alignment the saving was 0.212 [−0.595, 1.301]. The change was −1.504 [−2.410, −0.357]. Log rank did not confirm the joint harm criterion. The direct effect matches the earlier 48-test analysis. This 88-test family has wider adjusted intervals and the direct log-rank interval now includes zero. The experiments share controls.

For radial, the change due to alignment was 1.609 millinats more favorable at width 384 than 192 [0.407, 2.695]. Even so, neither wider insertion beat its own baseline under the joint rule. In the opposite direction the width differences favored the smaller models for both scorers. [All adjusted intervals](tests.csv) · [Joint decisions](decision.log)

## Exploratory finding after the primary analysis

![Opposite loss changes](reciprocal.png)

We paired the two readers by width, scorer, start and data order. Alignment reduced one loss and increased the other in 24/24 small dot, 23/24 small radial, 24/24 wide dot and 24/24 wide radial fits. Within each setting, correlations between the two changes ranged from −0.994 to −0.981. We checked the signs against the original per-document scores. The 96 fits are dependent. No binomial significance test or generalization claim follows.

A possible explanation is that inverse rotations displace similar states in approximately opposite directions. If readers are also locally similar, their loss changes can cancel to first order. This would be possible without a tradeoff intrinsic to the learned task. The swap experiment does not directly measure the gradients.

## What the maps look like

![Equivalent angles](angles.png)

The largest angle averaged 3.37–4.47 degrees for matched maps. Roughly 13–14% of directions accounted for half the squared displacement. Fitting shuffled pairs gave much larger rotations. That control tests broken correspondence, with a very different movement size. Beating it alone would be weak evidence. [Spectral definition](SPECTRUM.md)

[Protocol](PLAN.md) · [Proof and counterexample](proof/README.md) · [Independent reconstruction](audit_map.log) · [Paired values](reciprocal.csv)

48 single-GPU jobs used 11,298 L4 seconds. The audit verified 192 training replays, 192 maps and all interval endpoints. Run `python decision.py` and `MPLBACKEND=Agg python reciprocal.py` with the aggregate tables. Raw replay and angle reconstruction require the private arrays.
