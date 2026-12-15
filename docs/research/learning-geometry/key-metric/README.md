# A query can move without changing attention

Take keys (1, 1) and (1, −1) and a zero query. Both keys start with half the attention. Move the query two units horizontally. Both scores increase by two and the probabilities stay equal. Move it two units vertically instead. The scores become +2 and −2 and the first key gets 98.2%. Here the score is the unscaled dot product. [Turn the query yourself](https://www.raulv.dev/KAM/results.html#key-metric).

We measured this distinction after [one readout update](../quarter-step/). For each causal prefix we held the native input and keys of each block fixed. We removed one component of the update, measured how far the query moved and compared attention distributions before and after removal.

![First step squared query movement versus attention change](routing.png)

## What changed in the decoder?

The part that flips sign after a 90° rotation accounted for most of the directional movement. In the original random perpendicular model its attention change was just **1.63% of the radius-only change**. Centering the features brought that ratio to **106.6%**. The comparison reversed in 10 of 16 centered starts versus none of the original starts. The diagonal model gave 1.63% and 112.0%, with 13 of 16 centered starts above parity.

This was more than a denominator effect. With random perpendicular projections the direction-sensitive part moved attention 4.94 times as much in absolute terms after centering. Removing the full update moved it only 0.169 times as much. The absolute changes are tiny.

| Random perpendicular | Full | Radius | Survives 90° | Flips at 90° |
|---|---:|---:|---:|---:|
| Original | 2.237 | 2.167 | 0.011 | 0.035 |
| Centered | 0.379 | 0.163 | 0.006 | 0.174 |

Units are billionths of a nat of KL divergence per attention distribution. Components can reinforce or cancel one another. Entries need not sum. Among the two angular components alone, the flipping component's share of the sum of individual effects moved from 76.6% to 96.1% by squared displacement and 76.2% to 96.5% by KL. These are ratios of means. The chart uses the full edit as denominator separately in every row.

## Derivation

Let p be the original attention over permitted keys and d the score changes. The new distribution is pᵢ exp(dᵢ) / Z where Z = Σ pᵢ exp(dᵢ). Substituting into the log ratio gives

    KL(original ‖ edited) = log Z − Σ pᵢ dᵢ.

Subtracting the same number from every score leaves the probabilities unchanged. Center d at its weighted mean. Expanding the exponential and logarithm around zero gives a local approximation

    KL ≈ ½ Varₚ(d) = ½ Δqᵀ Covₚ(keys) Δq / 32

for our head width of 32 and scores scaled by 1/√32. This weights a query movement by how much it separates the keys the model attends to. In the two-key example with vertical movement y, the exact expression is log cosh(y) and the estimate is y²/2. At y = 2 those are 1.325 and 2.000. The approximation can be poor for large changes.

[Four Lean statements](Tilt.lean) · [Axiom audit](Tilt.log). These check the log ratio and divergence identity for a positive supplied normalizer, invariance of the variance to a common shift and unchanged probabilities under a constant shift. The Taylor approximation is analytical and numerically tested, outside that proof.

## Audit and scope

This is a descriptive CPU replication, using the same 16 starts, four training conditions, two blocks, three heads and second minibatches of 32 × 150 targets as the first-step study. All 64 original native losses and component energies matched exactly. The CPU initializations previously differed from HPG. We checked direct log-softmax KL against the centered calculation including singleton prefixes. Across 1,536 start, condition, block, head and edit means the largest relative error from using half the variance was below 0.002%. This is a local result at one tiny update. The downstream loss study edited both blocks together. This diagnostic fixes each block's input separately and cannot measure whether a change improves prediction.

[Head means](heads.csv) · [Overall means](summary.csv) · [Measurement](measure.py) · [Plot](plot.py). O and P are random perpendicular and diagonal, N and C original and centered, u survives a quarter turn and v flips. CSV KL uses nats.
