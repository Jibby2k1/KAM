# The same starting model can learn in a different direction

The [paired features](../paired-directions/) lean toward adding their two outputs at the first update. Changing only the coordinates in which AdamW takes that update nearly erased the preference. The more balanced update was slightly worse on the next training batch.

![AdamW feature rotation and the first readout-only step](basis.png)

## Rotate the optimizer, keep the predictor

We start with two features per query plane. A rotation by 45° puts their sum and difference on separate axes. Rotate the readout back and the model has exactly the same representational capacity. At initialization the readout is zero and predictions match. But AdamW normalizes each gradient component separately. Normalizing the sum and the difference individually can give each about half the squared update length, even when one gradient was much larger.

[Work through a two-coordinate example](DERIVATION.md) · [Five Lean checks](Basis.lean) · [Axiom audit](Basis.log)

The first two blocks are pooled in this diagnostic. For random perpendicular projections, the sum share fell from 88.18% to 50.07%. Rotating the output axes instead gave 89.06%. With sum-and-difference initialization, the three shares were 88.68%, 50.06% and 88.97%. With centered features the share was already close to half. Changing basis had little additional effect there.

## Did a balanced step predict better?

We trained the readout for one step on 32 windows and measured its effect on the next 32 disjoint training windows. We held all other weights fixed. The angle measurement compares the update with the next batch's descent direction. A cosine of one means exact alignment. All interventions in the table have the length of the ordinary first AdamW readout step within each fit.

| Direction, random perpendicular start | Cosine | Next-batch loss saved, millionths of a nat per token |
|---|---:|---:|
| AdamW | 0.600 | 3.42 |
| AdamW in 45° feature basis | 0.553 | 3.18 |
| Plain gradient | 0.938 | 5.42 |
| Gradient from the mean feature alone | 0.852 | 4.90 |
| Gradient after subtracting the mean term | 0.466 | 2.67 |

For the random perpendicular start, ordinary AdamW had 0.0472 [0.0305, 0.0732] more alignment than the rotated update. How the two directions divided their length between sum and difference contributed +0.0973. The change of direction inside those two subspaces contributed −0.0501. We averaged the two orders of substituting lengths and within-subspace directions. The net difference in actual next-batch loss saved was only 0.239 [0.178, 0.307] millionths of a nat per token. The sum-and-difference start showed the same direction.

The plain gradient comparison was added after observing the alignment. It beat the native update in all 16 starts for each initialization. The mean term alone also beat it in those comparisons. These two directions were applied to the original uncentered model. They are not two additive loss contributions. Each was separately normalized to the same step length.

The result cautions against treating balance as a goal by itself. A feature shared across positions can carry a useful learning signal. Whether that signal helps prediction after training or on other sources remains open.

## Checks and limits

This CPU replay uses the first two training batches from 16 starts. We checked the original step shares against the archived GPU runs, initial logits against dot, analytic transformations against automatic differentiation, and recovery under 90° rotations. The 37-angle sweep is descriptive. Primary intervals use 100,000 paired resamples of starts, adjusted over 24 comparisons. The secondary eight contrasts use a separate adjustment. Actual readout-only losses were evaluated in float64. The experiment does not test a full optimizer change, multiple updates, or held-out transfer.

[Angle sweep](angles.csv) · [Primary comparisons](gates.csv) · [Alignment and loss decomposition](decomposition.csv) · [Matched lengths](summary.csv). O and P denote random perpendicular and sum-and-difference starts. Input refers to the feature axes of the concluding linear map. The primary effect is the reference minus the rotated feature basis. Loss entries are in nats per token except columns marked microgain.
