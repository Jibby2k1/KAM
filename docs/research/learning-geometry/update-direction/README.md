# The first few updates predicted the wrong winner

A [one-step diagnostic](../optimizer-basis/) suggested following the current gradient could help a paired query learn. We trained the decoders for 512 updates. Following that gradient saved a little loss during the first 32 batches across **all 16 starts** for both initializations. On every subsequent complete pass through the training set it lost across all 16 starts for both initializations.

![Training loss savings and alignment with the AdamW step](direction.png)

## What changed?

Each decoder learns an extra correction to the query using pairs of features. We intervened only on the 384 coefficients mapping those features back into the query. All other parameters used AdamW. At each update we calculated the AdamW data step that the current model would have taken. We preserved its joint length and the separate weight decay while substituting the direction of the current clipped gradient or the running first moment. We also trained unchanged AdamW and dot controls.

The counterfactual length belongs to each model at its own current weights and optimizer state. Different trajectories can have different step lengths. The largest relative discrepancy from the requested length was below 0.000008. Gradient and momentum directions agreed on the first step. The two interventions then diverged.

## Why a short test can mislead

A step along the current gradient maximizes the linearized loss decrease at fixed length. [Derivation and Lean checks](DIRECTION.md). The advantage on another batch depends on how much the gradient changes in the direction separating the two updates. The theorem makes no promise about later checkpoints. In the last 256 updates, the average cosine between AdamW and momentum on the original random-perpendicular model reached 0.93, compared with 0.40 for the current gradient. Alignment alone does not establish why the results changed.

| Update range | Gradient saving vs AdamW | Momentum saving vs AdamW |
|---|---:|---:|
| 1–32 | +0.069 [0.060, 0.081] | −0.0004 [−0.008, 0.008] |
| 33–128 | +0.016 [−0.118, 0.107] | −0.008 [−0.109, 0.073] |
| 129–256 | −0.464 [−0.558, −0.365] | −0.063 [−0.170, 0.026] |
| 257–512 | −0.873 [−1.036, −0.723] | −0.102 [−0.250, 0.005] |

These are mean **pre-update** training loss savings in millinats per token for random perpendicular initialization. The effects are small. The sum-and-difference initialization followed the same pattern.

A post hoc check verified that each consecutive 128-update pass contained every one of the 4,096 windows exactly once in a shuffled order. Whole-pass gradient savings were +0.029, −0.464, −0.802 and −0.943 millinats. The first full pass was inconclusive. The decline from pass one to four was 0.973 [0.762, 1.189]. This controls the example inventory. It cannot disentangle repeated exposure from learning rate or model age. Stored batch means support pass averages only.

## Did predictions improve outside training?

| Source | Gradient vs AdamW | Momentum vs AdamW | Momentum vs dot |
|---|---:|---:|---:|
| Europe PMC | −0.239 | −0.016 | +0.351 |
| Kubernetes | +0.269 | +0.102 | −0.299 |
| Reuters | −0.828 | −0.138 | +1.146 |
| BillSum | −0.971 | −0.107 | +1.533 |

Random perpendicular model, same units. Across both initializations, the gradient lost to AdamW on both familiar sources and was unresolved on the external panels. All eight momentum versus AdamW intervals included zero. Neither intervention met the five-millinat prediction threshold against both AdamW and dot. The small advantages over dot on familiar sources cannot be attributed to the optimizer change.

## Evidence

These four sources had previously been examined. We verified 32 bundles across 16 starts, including original training hashes, and reproduced all 40 held and 16 training contrasts independently. HPG used 643 L4 seconds over 15 Joel Harley and ten SPS jobs. Held intervals used 50,000 paired bootstrap draws over starts and six journals, 82 Kubernetes groups, or individual familiar windows. Training intervals used 100,000 draws of paired starts. We applied 95% Bonferroni intervals separately over 40 held, 16 training and 24 exploratory pass comparisons. The registered directional criterion also required 13 agreeing starts.

[Held loss, perplexity and accuracy](metrics.csv) · [Held contrasts](gates.csv) · [Training contrasts](training.csv) · [Step geometry](trajectory.csv) · [Exploratory passes](passes.csv) · [Pass alignment](alignment.csv) · [Plot script](plot.py). CSV losses use nats. O and P are random perpendicular and sum-and-difference, N original, G gradient, M momentum and D dot. Wire denotes Reuters and abstract denotes Europe PMC.
