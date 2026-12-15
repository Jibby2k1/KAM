# The spline bends pushed predictions in the wrong direction on average

[Original query experiment](../query-splines/) · [Worked example and Lean proof](DERIVATION.md)

What if the network learned a useful change and simply overdid it? We kept the trained intercepts and slopes, removed the nonlinear hinge terms, and measured how each token score changed when we restored them. We then took smaller or reversed steps along that line in output scores.

![Initial slopes and measured changes in loss](lift.png)

| Panel | Knots | Initial slope | Full | Half | Reverse |
|---|---|---:|---:|---:|---:|
| Europe PMC | Fixed | −1.073 | −1.649 | −0.679 | +0.511 |
| Europe PMC | Movable | −0.607 | −0.721 | −0.332 | +0.495 |
| Kubernetes | Fixed | −1.985 | −2.460 | −1.111 | +1.516 |
| Kubernetes | Movable | −0.874 | −0.967 | −0.460 | +0.781 |

Values are millinats saved per target relative to deletion, with slope per unit of restoration. The negative slopes rule out a benefit from **any shared positive scale** along this line for each reported sample mean. The exact saving is the scale times the initial slope minus a nonnegative divergence. For example, on Kubernetes the fixed bends cost 1.985 from the direction itself and another 0.475 from the divergence at full strength.

Reversing the change beat deletion by the registered rule in three cells. Fixed knots on Europe PMC were inconclusive (12/16 positive, adjusted interval −0.321 to +1.572). Reversal requires both sets of output scores. This is a within-model diagnosis on previously examined samples. It establishes neither a general recipe for training nor an advantage over dot attention. The movable model also has fewer knots, so the comparison cannot isolate mobility.

## Audit

After 512 updates, 32 replays matched their parent runs across 16 starts and two models. The 25 HPG L4 jobs used 289 GPU-seconds, 17 jobs on Joel Harley and eight on SPS. The two panels have 38,400 and 15,000 targets per fit. We resampled starts and source groups independently with replacement (six journals or 82 Kubernetes groups), keeping paired comparisons intact across 50,000 draws. The decision required 13 agreeing starts and a Bonferroni-adjusted 95% interval excluding zero across 16 tests. Six journals give limited information about transfer to other journals.

[All decisions](gates.csv) · [Loss decomposition](metrics.csv) · [Plot script](plot.py). CSV losses use nats. S denotes fixed and K movable.
