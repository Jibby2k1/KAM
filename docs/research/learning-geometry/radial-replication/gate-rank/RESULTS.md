# The gate moved words up the list while making predictions worse

Compared with either a fixed mixture or a gate trained on shifted features, the learned prefix gate improved mean log rank but increased mean log loss in both scorers on both panels. Rank only measures position. A token can move up when other probabilities fall faster than its own.

![Rank declines contribute more loss than rank improvements with falling probability](events.png)

## Did this happen to the same words?

Yes. In each row 24 paired fits scored the same 1,024 documents of 150 targets. Frequencies pool 3,686,400 fitted token predictions per row. The loss columns are contributions in millinats per target over all predictions, including zeros outside each event. The last column also includes the gains on unchanged ranks and on rank improvements without probability loss.

| Panel and scorer vs fixed mixture | Rank up and probability down | Loss from these reversals | Loss from rank declines | Net additional loss |
|---|---:|---:|---:|---:|
| RFC dot | 4.56% | 4.92 | 43.44 | 11.04 |
| RFC radial | 4.65% | 5.06 | 44.11 | 11.95 |
| CORDIS dot | 3.91% | 3.91 | 35.77 | 3.49 |
| CORDIS radial | 3.97% | 3.96 | 36.35 | 4.04 |

## What changed in the distribution?

If the correct token ranks k with probability p and the first k tokens carry mass M, then

    −log p = log k + log((M/k)/p) − log M.

For RFC dot against the fixed mixture, the three changes in millinats were −4.70, +42.46 and −26.72. The target moved up on average, but the gap between the leading tokens’ average probability and the target grew enough to overwhelm the other improvements. This concentration term rose across all eight comparisons. The identity accounts for the difference without explaining why the gate learned it. The leading set changes with rank.

## Scope

The [registered analysis](STATS.md) used six starts crossed with four orders, 50,000 paired bootstrap draws over starts, orders and RFC documents or 166 CORDIS funding calls, with 72 comparisons. Both sources had already been examined. Individual token assignments cannot be reconstructed from stored per-document totals. The audit reproduced the original training trajectories, totals and all adjusted intervals. The 24 successful jobs took 3,992 L4 seconds. One failed storage attempt used 161 additional seconds.

[All comparisons](tests.csv) · [Event partitions](events.csv) · [Audit](independent-audit.log) · [Mathematical examples](proof/README.md)
