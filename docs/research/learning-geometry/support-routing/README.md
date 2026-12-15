# A router learned how much to trust a count table. What survived a change of publisher?

The spline beat equally weighted forecasts on held-out documents from its training sources. On [The Carpentries](../carp-count/), the equal blend won. **Most of the damage occurred when the previous two tokens had never appeared together in the training table.** In that case the table still makes a forecast from shorter histories.

![Contribution to savings by support bin](support.png)

## A worked example

Take the Reuters mixture. On its held folds, about 10% of targets lacked a matching pair. On the outside publisher this rose to 36%. The router allocated just 19% to the count forecast there, down from the simple blend's 50%. Loss rose by about 0.106 nats per such target. Multiplying by 0.356 gives 0.0377 nats per target overall. That single group accounts for 86% of the router's net excess loss. On the BillSum mixture the corresponding share was 76%. This describes where loss occurred. Changing group frequencies alone cannot explain it. Some groups also changed which predictor was more useful.

| Perplexity ↓ | Reuters held folds | BillSum held folds | Reuters → new publisher | BillSum → new publisher |
|---|---:|---:|---:|---:|
| Equal weights | 19.73 | 10.62 | **271.39** | **304.54** |
| Fitted constant | 19.47 | 10.55 | 281.12 | 314.50 |
| Learned spline gate | **19.05** | **10.40** | 283.51 | 312.32 |

The spline beat a polynomial with the same number of coefficients on the outside publisher, yet lost to equal weights by 43.67 [33.22, 53.94] and 25.22 [17.92, 32.95] millinats per target. It also fell more than 0.2 percentage points behind the fitted constant on first guesses in both mixtures. The primary test failed.

## Can taking smaller steps fix it?

For the actual next token, let p be the decoder probability, q the count probability and m(w) their blend with count weight w. Define h as a proposed change to w. The loss saved is

    log m(w+h) − log m(w) = log(1 + h(q−p)/m(w)) ≤ h(q−p)/m(w).

If the right side sums to zero for every basis direction, no valid linear combination of those changes can improve total log loss on that sample. This is a statement about probability changes. It does not certify convergence of a nonlinear gate. [Three Lean statements](Route.lean) · [Lean 4.23.0 axiom audit](Route.log)

Starting at equal weights, the average initial slope toward the spline was positive on the outside publisher. Even choosing the best fraction of the step in hindsight saved just 0.042 and 0.463 millinats. Both best steps were small, 3.2% and 12.3%. Reweighting the held-fold slopes by outside group frequencies predicted 43.87 and 21.90 millinats of initial slope, well above the actual 2.63 and 7.49. The direction lost much of its usefulness within groups.

## Exploratory correction after inspecting the failure

For each frequency group, measure the average count weight on the router's fitting documents. Start at 50% and add half of the current weight's deviation from that stored average. For example, if the router usually gives a group 20% and gives this case 26%, use 53%. This keeps within-group differences while removing the learned group average. No outside labels or group statistics are required at inference.

Perplexity fell to **269.45 and 303.49**, saving 7.19 [5.70, 8.65] and 3.47 [1.90, 4.98] millinats over the equal blend. First-guess accuracy changed from 12.87% to 12.80% and 12.64% to 12.59%. The correction also saved 6.74 and 2.98 millinats at update 384. Reassigning the corrected weights randomly within groups hurt both endpoint forecasts. The corrected linear gate came within 0.35 millinats on both. On BillSum the gain over subtracting one global mean was unresolved at 2.63 [−1.58, 7.16]. The follow-up missed its full criterion. These opened data support neither a unique spline benefit nor a confirmed correction.

## Measurement

Two [training mixtures](../training-crossover/), each with three paired starts and two temporary branches switched off at update 256. Both checkpoints use frozen decoders. We used 512 calibration documents per source, four folds by document hash, and one common router across the six predictors in each training mixture. For the 88 outside posts we averaged the four routing probabilities per predictor, then scored each predictor separately. The same 13,200 targets are used in both columns. This publisher was previously studied. No additional independent publisher is claimed.

The logistic gate takes scaled log pair frequency, the count backoff fraction and total variation between forecasts. The spline adds three hinges on frequency. The matched polynomial adds powers two through four. The linear gate uses only the original three features. Slopes have a fixed quadratic penalty. Shared paired resamples of 58 article groups and three starts, 20,000 draws conditional on fitted gates, with Bonferroni adjustment over 12 primary or 10 follow-up comparisons. These intervals omit post-selection uncertainty. Direct full-vocabulary scoring reproduced every outside endpoint loss and first guess for all arms. In the CSVs wire means Reuters, bill means BillSum, fit means held folds, out means The Carpentries, and saving means comparator loss minus spline loss in nats. Offline group means and shuffled controls are diagnostics only.

[Primary scores](results.csv) · [Correction](center.csv) · [Slopes](direction.csv) · [Decomposition](parts.csv) · [Plot](plot.py)
