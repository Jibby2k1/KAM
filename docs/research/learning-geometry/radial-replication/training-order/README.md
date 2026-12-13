# What changes when the batches are shuffled?

With ordinary next-token training, radial attention lowered calibrated perplexity from 147.99 to 146.69 on grant objectives and from 163.26 to 158.70 on city meetings. Both loss and correct-token rank improved on both panels in 20 of 24 pairs. Six new starts crossed with four batch orders passed the registered test on these previously evaluated texts.

[Explore the seven checkpoints](https://www.raulv.dev/KAM/order-lab.html)

![Paired differences by initialization and batch order](split.png)

The bottom right square is the same training pair on both panels. It produces the largest meeting improvement and the only grant loss. Picking the most successful run on one genre would have been a poor way to choose a model for the other.

## How large is the improvement?

| Fixed panel | Attention | Raw perplexity | Calibrated perplexity | Top one | Mean reciprocal rank |
|---|---|---:|---:|---:|---:|
| Grant objectives | Dot | 152.16 | 147.99 | 13.95% | 0.2306 |
| Grant objectives | Radial | 150.57 | 146.69 | 14.01% | 0.2314 |
| City meetings | Dot | 167.17 | 163.26 | 10.99% | 0.1972 |
| City meetings | Radial | 162.12 | 158.70 | 11.18% | 0.1995 |

| Dot minus radial | Loss saved, millinats per target | Mean log rank reduction | Pairs positive on loss | Pairs positive on rank |
|---|---:|---:|---:|---:|
| Grant objectives | 8.84 [2.56, 16.06] | 0.00579 [0.00178, 0.00999] | 23/24 | 22/24 |
| City meetings | 28.33 [12.33, 45.31] | 0.02052 [0.00768, 0.03454] | 22/24 | 22/24 |

Every start averaged over orders and every order averaged over starts favored radial for both metrics on each panel. Exhaustive resampling confirmed all four interval signs. Eight single-GPU jobs took 1,917 L4 seconds including the two replay controls.

The earlier grant test with nine starts and one order was inconclusive under ordinary training. That analysis also resampled funding calls. This replication holds the panels fixed, so the two uncertainty estimates answer different questions. The new evidence supports an average training advantage over matched dot attention at this scale on these texts. The two-token count reference still leads on grants with perplexity 120.94. These results alone cannot establish a general pretraining advantage or a long-range retrieval mechanism.

## How much depends on the shuffle?

| Share of variation in the 24 loss savings | Starting weights | Batch order | Interaction |
|---|---:|---:|---:|
| Grants | 45.8% | 5.7% | 48.5% |
| Meetings | 40.2% | 11.8% | 48.0% |

An order with a consistently large gain across starts would produce a column effect. A shuffle helping one start much more than another contributes to the interaction. Nearly half the observed variation falls into that interaction on each panel. These are descriptive percentages for this grid.

The earlier estimate of 94% on grants concerned **uncertainty in a mean** when resampling starts and calls at one fixed order. Here we can separate starting weights from order. For the new grant mean, the exact crossed bootstrap variance shares are 68.9% for starts, 12.8% for orders and 18.3% for the interaction. See the derivation below.

## How the comparison works

We retrained the two small decoders on the same text using ordinary next-token loss. Radial subtracts half the squared key length from each dot product before scaling. The two models share the same parameter shapes, starting values, minibatches and optimizer in every pair. A detached probe records diagnostics without adding gradients to the decoder. Each fit sees two complete shuffled passes of 32,768 windows, totaling 9,830,400 target presentations. Only the original development data determine temperature.

The six initializations are new. Order 0 repeats the earlier batch order and orders 1 through 3 are new. We kept the [1,024 grant objectives](../grant-objectives/README.md) and [533 meetings](../teacher-removal/README.md) fixed. The two panels use the same fitted models. The meeting average weights Seattle and Long Beach equally. We did not pool the previous starts into this decision. This is a training replication on opened panels.

We verified training traces, all training rows, calibration and previous scores for both models at the original control seed. We checked common initial states and every epoch permutation. The [registered analysis](PLAN.md) uses 200,000 paired resamples. Each resample draws six starts and four orders with replacement, then averages their full rectangle. All four final intervals use a two-sided Bonferroni adjustment at family level 95%. The result conditions on these texts and the observed training conditions. Six starts and four orders are limited support for tail estimates.

A win requires both lower bounds above zero, favorable means for every order and the same five or more starts favorable on both loss and mean log rank. A loss reverses all signs. Other results remain unresolved. Earlier checkpoints describe learning and cannot select a winner. Top-one accuracy and reciprocal rank are descriptive. In the downloadable contrasts, positive values favor radial for costs and dot for accuracy and reciprocal rank.

## Why the 24 pairs are related

A shift shared by a whole row repeats four times. A shift shared by a column repeats six times. Subtract the grand mean from each row mean and each column mean to get the two main effects. The interaction is the part left in each cell after subtracting the grand mean and both effects.

Write S, O and R for the mean squares of these three components over all 24 cells. Orthogonality gives the observed variance S + O + R. The variance of the resampled **average** is different.

$$
\operatorname{Var}_*(\bar D^*) = S/6 + O/4 + R/24.
$$

The [Lean derivation](proof/README.md) covers the finite rectangular identity and uniform resampling. As a separate numerical audit, we enumerated all 11,943,936 ordered resamples by grouping them into 16,170 distinct multiplicity patterns. We weighted each pattern by its exact count. This checks simulation error conditional on the observed grid. It cannot establish population coverage.

[All fits](cells.csv) · [Paired differences](savings.csv) · [Scores](scores.csv) · [Tests](tests.csv) · [Variance split](decomposition.csv) · [Effects](effects.csv) · [Agreement](concordance.csv) · [Exhaustive audit](exact.csv) · [Probe diagnostics](probe.csv) · [Checks](audit.log)

The aggregate tables reproduce the figures. Full training replay also requires the archived input windows, development split and control records. Source data include the [European Commission CORDIS H2020 export](https://cordis.europa.eu/data/cordis-h2020projects-csv.zip) and [MeetingBank](https://doi.org/10.5281/zenodo.7983743).
