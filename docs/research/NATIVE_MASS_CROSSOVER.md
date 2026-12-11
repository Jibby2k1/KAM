# Restoring just enough probability to the copy-miss class

Conditional retention improved independent Richmond Fed predictions in aggregate. On targets absent from memory, the standalone decoder got better at selecting among the outside tokens and gave that whole group too little probability. This follow-up changes the probability of the group while holding the trained token probabilities within it fixed. [Independent Richmond result](CONDITIONAL_RETENTION.md)

## What the swap isolates

For each context, the native decoder assigns a total probability to tokens the memory can copy. It assigns the rest to tokens the memory cannot copy. The probability of a gold token is the product of the probability of its group and its conditional probability within the group. We replay both ways of substituting one factor between the ordinary and trained checkpoints. This leaves a valid probability distribution and uses no gold label to decide which probability to restore. Labels determine which term is scored afterward.

Consider a context where the trained decoder gives the actual token a 20% chance within its group, but gives the group just 10% of the mass. The standalone prediction is 2%. If the ordinary decoder puts 30% on the group, replacing 75% of the trained group mass restores the group's probability to 25%, and the final token probability becomes 5%. On contexts where the observed token is in the other group, that same transfer can hurt. That cost needs its own score.

## Frozen-checkpoint evidence

The paired development panel contains 220,621 targets per seed from 256 previously opened hosts. The ordinary copy support agrees exactly across the five checkpoint arms. We replay the native losses recorded by the training jobs and bootstrap whole hosts. Full crossover and partial interpolation completed on non-Bala HiPerGator jobs 55245451 and 55245608.

| Ordinary weight in class mass | Native gain on copy hits | Native gain on copy misses |
| ---: | ---: | ---: |
| 0% | +10.397 [9.963, 10.823] | −6.175 [−6.744, −5.626] |
| 50% | +5.423 [5.018, 5.823] | −0.362 [−0.878, 0.153] |
| 75% | +2.835 [2.435, 3.229] | +2.368 [1.864, 2.875] |
| 100% | +0.177 [−0.224, 0.569] | +4.989 [4.485, 5.497] |

All entries are millinats per target against ordinary training. The full swap recovers 11.164 millinats on copy misses relative to the trained decoder with its own mass, and it fails the copy-hit gate. The reverse swap, retaining the trained mass and restoring the ordinary conditional probabilities, loses 11.164 on misses relative to the ordinary decoder. The shuffled control draws ordinary mass from a different host in the same prefix-length and support-size bins. It performs much worse than aligned mass on both strata. Since the same conditional factors cancel in that comparison, the aligned-minus-shuffled mass difference is identical across training arms.

The fixed 75% rule improves both strata against ordinary in all three seeds. We chose it from the original two endpoint scores before evaluating intermediate mixtures. The convexity of negative log bounds the new loss above by the interpolation of endpoint losses. At 75% this gives conservative average gains of 2.732 and 2.198 on hits and misses. The per-target check verifies the bound throughout the experiment.

![Intermediate restoration preserves gains on both groups. The dotted lines show the guaranteed gains from endpoint interpolation.](../demo/native-mass-crossover.png)

This is a two-decoder intervention on opened data. It shows that there is room to improve both strata compared with ordinary and that restoring more mass trades copy-hit gains for copy-miss gains. The trained conditional decoder with its own mass still has higher pooled native gain than the 75% mixture. The experiment supplies a mechanism for a training study. It leaves single-decoder learning and source-disjoint transfer open.

For a fixed copy-support partition, the Fisher energy of a directional score separates into the energy of the class-mass score and the energy of the conditional token scores. The cross term vanishes because the conditional score has zero mean within each class. This justifies matching native event KL against a full native KL as a mechanism control. Shared network parameters can still couple the two loss gradients. [Finite Fisher decomposition in Lean](SupportScoreFisher.lean) · [Axiom audit](support-score-fisher-lean.txt) · [Paired scores and accounting](NATIVE_MASS_CROSSOVER_RESULTS.json)
