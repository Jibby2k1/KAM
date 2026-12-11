# Does frozen geometry know which older continuation to trust?

A direct conditional probe finds predictive information in the frozen query and key geometry. It improves ranking when the correct continuation is among lexically tied candidates. The same fitted signal does not improve ordinary next-token likelihood when folded back into the count cache.

![Conditional geometry beats age and shuffled features in candidate choice. Native full-byte gains remain close to zero.](../demo/conditional-address-geometry.png)

## Compare candidates with equal lexical evidence

A group offers a candidate token once for each distinct continuation. Its members have the same exact suffix depth, cumulative count at that depth, and multiplicity inside the depth bin. The last condition matters. An occurrence with a deeper match can contribute to a shallower count, so equal cumulative counts alone do not give equal conditional probabilities. After refinement, the count cache gives candidates within each group an equal prior.

A convex softmax probe learns coefficients for position age and the average frozen query-key cosine per attention head. An age-only probe controls for recency. A second probe rotates the geometry vectors among candidate tokens within each class before fitting. The rotation preserves the original ages, lexical counts and set of labels. The procedure uses 96 fitting hosts and 32 fit-side selection hosts for regularization and native calibration. It never gives the target token identity to the inference features.

## The signal is detectable in the conditional task

| Model | Correct-token choice on target-present classes |
| --- | ---: |
| Age only | 17.73% |
| Geometry with train-time shuffle | 18.26% |
| Frozen geometry plus age | 20.10% |
| Learned geometric probe after test-time shuffle | 17.32% |

The evaluation covers 1,794 target-present ambiguous classes across 128 host-disjoint archived development hosts. The geometric probe improves conditional log loss over age by **14.44 [8.20, 20.93] millinats per class**, and over the trained shuffle by **14.15 [7.09, 21.45]**. Both pass the preset 5 millinat threshold, and all three paired seeds improve. Rotating geometry at test time while keeping fitted coefficients fixed costs **21.97 [12.85, 31.08]**. Intervals pair entire hosts and average paired checkpoint effects. This intervention concerns the probe's inputs and establishes their effect on probe predictions. It leaves the causal role of those features in the unmodified language model open. [Controlled mechanistic interventions](https://chanlawrence.me/publication/chan-2022-causal/) · [Sparse circuit analysis](https://openai.com/index/understanding-neural-networks-through-sparse-circuits/)

## Conditional gains do not become native gains

The bounded native read keeps each lexical class's probability fixed. Dose selection switches off the geometry correction entirely in two seeds. The geometry arm changes likelihood by **−0.029 [−0.056, −0.003] millibits per byte** versus counts, below the separate 2 millibits per byte improvement gate. These results establish an accessible geometric signal on a specified conditional task. They give no native advantage on the archived panel and no fresh transfer or pretraining evidence.

The independent CPU census agrees exactly with the GPU probe's class counts. Of the 1,385 target-present fitting cases, only 23 occur under a lexical signature whose correct token differs in another fitting host. The fitting partition offers just three such cross-host signatures. Archived development has seven; all are one-token suffix matches. These are observed matching contexts with different labels. They offer a data check on how much cross-host contrast the ordinary fitting tape supplies, without deciding the cause of the native performance gap.

## Aligning conditional training to the native loss

At the count reference, the derivative of ordinary token log loss is a weighted sum of the conditional derivatives. A class's weight is the frozen probability mass it assigns to the observed token, divided by the entire predicted probability of that token. This is its observed-token responsibility. Weighting the convex fit by this quantity aligns its local gradient with the native objective up to a common factor at the reference. The equivalence is local, with fixed responsibilities. [Four Lean checks](ConditionalGeometry.lean)

This exploratory variant improves by **0.081 [0.020, 0.146] millibits per byte** over the unweighted geometry fit, but gains only **0.052 [−0.016, 0.123]** over the count baseline. It drops the direct conditional advantage and shrinks the effective fitting sample from 1,385 target-present classes to 496–517 under the unequal weights. It misses the native advancement rule. The December 10 federal tape remains sealed.

The three probes and three weighted fits completed on HPG RTX 6000 arrays 55215914 and 55216377 with zero Bala use. CPU census 55215963 independently agrees with the GPU class counts on all fit and evaluation portions. A superseded probe launch was canceled before results were collected. [Unweighted probe](CONDITIONAL_ADDRESS_RESULTS.json) · [Lexical conflict census](CONDITIONAL_ADDRESS_CONFLICTS.json) · [Weighted fits](CONDITIONAL_ADDRESS_WEIGHTED_RESULTS.json) · [Paired objective comparison](CONDITIONAL_ADDRESS_OBJECTIVE_COMPARISON.json)
