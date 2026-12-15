# The branch reacted to the source, but independent starts added more

[Restoring the learned query correction](../branch-transfer/) helped on Reuters and BillSum and hurt on Europe PMC and Kubernetes. Could a model use the passage itself to decide how much to trust that correction?

![Final weights and mixture savings](trust.png)

Start each passage with equal odds for the original model and a copy with its two query corrections switched off. Update the odds by the probability each gave to the token just observed. Use the new weights only for the **next** prediction. The [sequence identity](../sequence-trust/) lets us score this predictor from saved window losses. The left panel shows the final weights after all 150 predictions. The wide bars describe variation, not confidence intervals.

## A stronger control changes the interpretation

For the nonlinear model, final average trust in the correction was 43% on Europe PMC, 36% on Kubernetes, 60% on Reuters and 62% on BillSum. The mixture improved on always restoring the correction on both external panels. It did not beat both fixed choices on any source.

The rule uses two forward paths. We compared it with the same rule combining two independently initialized models, both with the correction enabled. We paired adjacent seeds and averaged the two corresponding on/off losses per pair. This controls path count. The independently trained pair stores more parameters, and we did not measure latency here.

| Panel | Saving from two starts over on/off | Over a hindsight choice of on or off |
|---|---:|---:|
| Europe PMC | 35.82 [32.08, 39.14] | 34.10 |
| Kubernetes | 38.84 [31.58, 48.53] | 36.89 |
| Reuters | 23.91 [22.28, 25.54] | 21.49 |
| BillSum | 22.06 [20.53, 23.79] | 19.42 |

All entries are millinats saved per token. The last column is a post hoc comparison of panel means. The hindsight selector gets the correct answers to choose **one setting per window**. It cannot switch for each token. These results do not bound a more flexible predictor.

## Why two starts won

Let x and y be the per-token log losses of two models on a 150-target passage. The mixture's saving over their average loss is

    log cosh(75 × (x − y)) / 150.

This follows by factoring the geometric mean out of the arithmetic mean of the two likelihoods. See the [related derivation](../pair-diversity/). A large value means that the models disagreed about the likelihood of the entire observed passage. It does not measure semantic differences or prove that the resulting model is good.

On Kubernetes the two original models started with a 2.16 millinat disadvantage in average member loss relative to the on/off pair. Combining them saved 41.84 versus just 0.84 from combining on and off. The difference more than covered the disadvantage. The linear control showed the same qualitative pattern on all four panels.

## Checks

All panels were previously examined. We checked the original file hashes before scoring. The 16 fixed comparisons use paired starts, the eight two-path controls use eight nonoverlapping adjacent pairs. Both resample journals, Kubernetes groups or individual familiar-source windows with 50,000 draws. Intervals are adjusted at 95% within each family. For a positive on/off claim we required at least one millinat, a positive lower bound and 13 of 16 starts or seven of eight pairs in favor. A second calculation reproduced the estimates and intervals. The likelihood decomposition and hindsight comparisons are descriptive.

[Tests, positive favors on/off](primary.csv) · [Window summaries](primary-summary.csv) · [Components, positive advantage favors independent starts](components.csv) · [Plot script](plot.py). CSV losses use nats.

## What did updating trust itself buy?

Resetting the two weights to 50/50 before every token keeps both paths and removes the effect of history. Against that control the nonlinear sequence rule saved 0.284, 0.496, 0.799 and 1.288 millinats per token on Europe PMC, Kubernetes, Reuters and BillSum respectively. All 16 starts favored history in every panel for both architectures. Only nonlinear BillSum passed the one-millinat point threshold plus the sign and adjusted interval checks [0.932, 1.716]. This isolates a small benefit of updating weights while leaving the stronger independent-start comparison intact.

[Eight comparisons](token.csv) · [Token mixture summaries](token-summary.csv)
