# Better individual predictions or better combinations?

Two specialists beat an ordinary model paired with a specialist on average across all four opened panels. The main reason was stronger individual predictions. On BillSum, the mixed pair actually got more benefit from combining forecasts.

![Quality and the benefit of combining forecasts](diversity.png)

This extends the [adjacent-seed comparison](../sequence-trust/) to every pairing of the same 16 starts. A is an ordinary model. T is a model trained without repeat losses and scored with the fixed [continuation specialist](../space-specialist/). Each pair uses equal initial weights and updates once per token within a window.

## A worked decomposition

Consider two models that assign positive probabilities a and b to the same passage. The average of their individual losses is −(log a + log b)/2. The pair loses −log((a+b)/2). Subtraction gives the benefit of mixing relative to the average member.

    bonus = log((a+b)/2) − (log a + log b)/2
          = log cosh((log a − log b)/2).

The bonus is zero for equal probabilities and grows with the absolute log probability gap. Even a poor model that always loses can create a large bonus relative to the average. It is important to check performance against a strong individual model separately.

For each 150-token window we divide by 150. With the same marginal weighting of starts, the saving from replacing A/T with T/T equals

    (mean A loss − mean T loss)/2 + bonus(T/T) − bonus(A/T).

On BillSum with dot attention, the first term saves 30.84 millinats per token and the second costs 12.97, leaving a saving of 17.87. The second term tells us about relative likelihoods on whole passages. These scores cannot reveal which individual tokens or latent features caused the differences.

[Lean proof](Diversity.lean) verifies the log ratio, strict positivity for unequal probabilities and additive accounting identity. [Axiom audit](Diversity.log). The hyperbolic representation follows by substituting the definition of cosh. The numerical analysis also computed mixture loss directly from the two sequence likelihoods in log space.

## All pairings

| Panel | Quality | Change in mixing benefit | Dot total | Paired query total |
|---|---:|---:|---:|---:|
| Europe PMC | 3.04 | +0.17 | 3.22 | 3.03 |
| Kubernetes | 6.50 | −0.67 | 5.82 | 6.07 |
| Reuters | 8.98 | −1.17 | 7.81 | 7.71 |
| BillSum | 30.84 | −12.97 | 17.87 | 17.83 |

All values are millinats per token. The first two columns use dot attention. Totals use unrounded values. Positive favors two specialists. Each architecture includes 240 ordered A/T pairs with distinct starts and 120 unordered pairs of each identical type. These pairs share models. They are not independent observations.

We also compared 16 same-start A/T pairs to all different-start A/T pairs. Different starts saved 22.11, 23.42, 12.19 and 5.48 millinats per token for dot in table order. The average individual losses are identical by construction. All of this gain is in the mixing term. Changing the training start changes several things together, including initialization and data order.

Both total comparisons stayed positive for both architectures under each single-start deletion and each single evaluation-group deletion. These are sensitivity checks on previously examined data. They do not establish generalization. [Effects and deletion ranges](sources.csv) · [Losses, gains and gap quantiles in nats per token](scores.csv). In the files, cross means different starts and same means shared starts for A/T. The vs_better column uses the better of the two model types by panel mean.
