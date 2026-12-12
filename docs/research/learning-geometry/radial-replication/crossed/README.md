# The training sample changes what the first layer learns

[Compare the intact networks on eight panels](../source-cost/README.md)

The [earlier study](../penalty/README.md) found that removing the first layer’s key-length penalty could help or hurt the same architecture. Both news and medical text changed between the two training samples. We separated them by training all four combinations.

**Switching from news A to news B increased the benefit of removing the cost in all nine fresh starts on both evaluation panels.** Switching PubMed did so in five of nine. This result concerns two selected shards per source. It cannot establish why they differ.

![Learning curves for the four training samples](trajectory.png)

## How to read the figure

The left column asks what happens to next-token loss if we switch off the first-layer key cost at that checkpoint. The right column isolates targets where whitespace follows whitespace. Each fitted network predicts exactly the same tokens with and without the cost. Positive means removal helps. Compare blue with purple and orange with green to change news while holding the medical sample fixed.

The two pairs separate clearly by update 512. At update 1,024, removing the cost hurts overall on both news A combinations and helps on both news B combinations, on average. On whitespace continuations alone the mean effect favors removal in all four combinations. Switching news affects both the size of this gain and its balance against losses elsewhere.

| News / PubMed | Python standard library | NumPy |
|---|---:|---:|
| A / A | −23.39 | −22.59 |
| A / B | −15.30 | −12.52 |
| B / A | +26.84 | +18.59 |
| B / B | +28.87 | +24.29 |

Units are millinats saved per overall target by removing the first cost. A larger saving means the original trained system depended less successfully on that term under this intervention. It does not imply the new training sample made the unedited model better.

## Which source explains the difference?

For each news change, subtract the A result from the B result at fixed medical data. Average the two differences. For example, on Python the effects were +50.23 at PubMed A and +44.17 at PubMed B, giving +47.20. The medical effect averages the other two edges. Their sum equals the diagonal change from A/A to B/B. This identity holds at every checkpoint and for each loss component. We checked it numerically.

| Panel and contrast | Mean | Positive starts | Lower limits by group / start | Passed |
|---|---:|---:|---:|---|
| Python, both samples | +52.25 | 9/9 | 40.78 / 23.18 | Yes |
| Python, news | +47.20 | 9/9 | 35.03 / 26.04 | Yes |
| Python, PubMed | +5.06 | 5/9 | 1.39 / −18.34 | No |
| NumPy, both samples | +46.88 | 8/9 | 33.21 / 19.90 | Yes |
| NumPy, news | +39.00 | 9/9 | 23.03 / 19.14 | Yes |
| NumPy, PubMed | +7.88 | 5/9 | 2.05 / −13.79 | No |

The news contrast on continuation alone was +44.59 and +31.43 respectively. Descriptively, news A and B supplied only 100 and 25 whitespace continuations, compared with 6,702 and 6,313 from PubMed. Counts alone cannot distinguish repeated spaces, surrounding words, topic, gradient effects or sample order. PubMed’s uncertain contrast does not establish a zero effect.

## Scope and reproduction

We trained 72 radial models with nine fresh initializations, two orders and four combinations. Each fit used 4,915,200 targets from equal numbers of news and PubMed openings. Both code panels were previously evaluated, fixed and shared by all fits. They contain 35,100 and 7,200 targets respectively. The study tests replication over initializations on these panels. A gain from changing the evaluation rule cannot establish an advantage for a hybrid trained from scratch.

One additional paired-order replay matched all 12 checkpoint hashes and reproduced the prior final scores on both panels. Initial states matched across all eight runs per new start. The 18 HPG tasks used 974 L4 seconds. See the [frozen decisions](PLAN.md) for paired uncertainty and earlier [source controls](../online/README.md).

Run `python analyze.py`, `python verify.py` and `python plot.py` with NumPy and Matplotlib. The [standard library](stdlib.npz) and [NumPy](numpy.npz) arrays contain means by source combination, start, order, checkpoint, transition and loss component, plus final grouped sums and module counts. Transition order is other, enter, exit, continue. Components are total, binary event and within class. The [training implementation](scale.py) requires the original screened tensors and CUDA.
