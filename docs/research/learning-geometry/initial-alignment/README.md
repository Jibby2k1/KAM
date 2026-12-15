# When two losses agree before training

![Early and final gradients compared before training](alignment.png)

We asked the first block of a two-block decoder to predict the next token using its own output layer. We then compared two proposed changes to that block's weights. One comes from its local prediction error. The other comes from the final error after passing through the second block. Neither update has been applied.

Each dot represents a separate initialization paired with its first training batch. Vertical offsets separate dots. Dark bars show means. A cosine near one means the two gradients point in almost the same direction. These are raw gradients before clipping or AdamW.

| Auxiliary output layer | Dot mean cosine | Paired query mean cosine | Dot range over 16 starts |
|---|---:|---:|---:|
| Independent copy of final weights | 0.96098 | 0.96098 | 0.947 to 0.971 |
| Fresh random weights | 0.03772 | 0.03772 | −0.248 to 0.280 |
| Same weights, shuffled vocabulary rows | −0.01080 | −0.01080 | −0.141 to 0.118 |

The copied readout won both comparisons in every paired start. The smallest paired difference exceeded 0.68. Shuffling preserves the collection of rows and breaks their assignment to words. Average local gradient norms stayed within 2% of the final gradient norms in each condition. The direction changed much more than the length.

For a linear vocabulary map W and a one-hot target y, the gradient reaching its input is Wᵀ(p − y). Copying W gives both losses the same target row even before any learning. Different layer Jacobians and probabilities still matter. The comparison establishes the effect of changing the output map in these models. It does not isolate the target term from the probability term or explain the entire cosine.

## A second source of coupling

Detaching the second block cut its gradient path. Yet clipping all gradients by a common norm still lets the second block change the scale of the first block's update. As a diagnostic we shifted only the upper targets by one vocabulary ID modulo 2,046. The common clipping factor changed in all 96 cells, with a median absolute relative change of 0.40%. Clipping the groups separately left the lower gradient exactly unchanged. This tests a gradient pathway. It does not measure changes to optimizer steps or eventual loss.

## Scope and checks

Training data only. The first 32 windows of the seeded permutation of 4,096 training windows, 150 targets each, seeds 71000–71015. Each seed changes both initialization and batch. The two query variants start at identical logits and share their backbone. The second variant adds a zero-output residual from two orthogonal projections per coordinate pair and layer. They are paired controls, not independent replications. We exclude embeddings and position weights from the cosines. We include them and the auxiliary head in lower-group clipping. Layer normalization starts identically in all conditions.

[Per-start measurements](measurements.csv) include the rounded display's underlying numbers. Twelve independent backward checks on the first and last seeds reproduced both cosine and relative norm within 0.00001 absolute plus 0.00001 relative tolerance. This is an initialization diagnostic. It cannot establish that local training improves prediction.
