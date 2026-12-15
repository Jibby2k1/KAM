# A guarantee about trust and the comparison that changes its interpretation

One ordinary model and one [specialist-trained model](../space-specialist/) together beat the ordinary model alone across four previously examined panels. But the mixed pair consumes two models. With two different training starts, **two specialist-trained models achieved lower mean loss on every panel**. The difference was clear on Reuters and BillSum. This also held for paired nonlinear queries.

![Two baselines change the interpretation](trust.png)

## How to read the experiment

An ordinary model A trains on every target. T omits repeat losses in training and uses a fixed continuation predictor at inference. Each is a complete next-token model. In the left plot A and T share a training start. The comparison pair A/A uses two different starts. On the right, both comparisons use two T models from different starts as the reference. Orange also gives the mixed pair different starts, averaging both possible pairings. Positive means the mixed pair saves loss. All pairs use the same online rule.

| Dot model, millinats saved per token | A/T vs A, same start | A/T vs A/A, different starts | A/T vs T/T, different starts |
|---|---:|---:|---:|
| Europe PMC | 18.52 | 3.60 | −2.94 [−8.15, 0.17] |
| Kubernetes | 23.86 | 7.24 | −6.04 [−12.21, 1.23] |
| Reuters | 20.94 | 10.02 | −7.83 [−10.09, −5.70] |
| BillSum | 59.98 | 43.50 | −17.90 [−20.17, −15.78] |

## Work through the guarantee

Give two models equal weight at the beginning of each 150-target window. If they assigned probabilities a and b to the prefix observed so far and their next predictions are p and q, predict with

    (a p + b q) / (a + b).

For instance, if one model made the observed prefix three times as likely as the other, it gets three quarters of the weight. No future token is needed. Multiplying the prefix mixture (a+b)/2 by the new prediction gives (ap+bq)/2. Repeating this update from the empty prefix gives the mean of the two whole-sequence probabilities.

That mean is at least half the larger probability. Taking negative logs gives a worst-case cost of **one bit per window** relative to whichever of these two models best predicted that particular window. At 150 targets that is at most 4.621 millinats per token on average. The bound compares the mixture with its own members. A pair containing a different model can outperform it by more.

[Lean identities and bound](Trust.lean) · [Axiom audit](Trust.log). The third identity compares two independent mixtures with the same two choices tied together. With binary and conditional likelihoods (a,b) and (u,v), the product of means minus the mean of products is (a−b)(v−u)/4. Decoupling helps in probability exactly when the two parts prefer opposite models. Neither choice won against both fixed endpoints by the specified 5 millinats on both familiar panels.

## Evidence limits

This analysis reuses verified per-window log losses to compute exact sequence mixture scores up to floating-point rounding. We also checked explicit causal updates on synthetic sequences. The archive cannot recover per-token accuracy, posterior trajectories or runtime. The second comparison was designed after seeing the first. It matches model count and window length. Storage and latency were not equalized.

The first family uses 16 starts, 48 comparisons. The follow-up pairs adjacent starts into eight clusters, 40 comparisons. We resampled these units and six journals, 82 Kubernetes groups or individual Reuters and BillSum windows with 50,000 paired bootstrap draws. Intervals are 95% adjusted within each family. Earlier use of the panels and possible dependence between windows limit transfer claims. A second implementation checked all 88 means and interval endpoints.

[Sequence scores](runscore-metrics.csv) · [Initial comparisons](runscore-gates.csv) · [Two-model controls](runscore-controls.csv). Raw = A, target = T, binary = A mixed with its own repaired version, coupled = A/T, independent = separate binary and conditional choices. D denotes dot, O paired orthogonal queries. Wire denotes Reuters.
