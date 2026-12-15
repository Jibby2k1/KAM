# Confidence transfers, with a tradeoff between scoring rules

The reader trained to imitate feedback passed all three context-specific transfer tests on rOpenSci. Its perplexity improved from 230.92 to 230.21. A much simpler target did better on log loss. Fitting the same inputs directly to observed tokens reached **225.94**, beating imitation in all 16 starts. Excluding six partial overlaps left every decision unchanged.

There is a cost. Relative to the calibrated baseline, direct fitting reduced top-choice accuracy by **0.222 percentage points** and increased Brier loss by **0.00236**. The reader's changes on those two metrics were small and unresolved. These are [exploratory checks](exploratory.csv) with a separate family of nine simultaneous intervals, using the same resampling procedure. The accuracy difference for direct fitting was −0.357 to −0.095 points. Its Brier increase was 0.00130 to 0.00334.

Why can the scores disagree? Log loss strongly penalizes giving the correct answer very little probability. Accuracy only asks which token came first. Brier loss sums squared probability errors over all tokens. Improving one can come at a cost on the others. Identifying which particular predictions drove this tradeoff requires finer measurements.

A separate intervention used both models to choose the best matching confidence scale. It recovered 4.50 of the feedback model's 4.88 millinats of gain and passed the majority test. That explains much of the change in aggregate log loss without implying that the models make the same predictions.

![Nine paired comparisons](transfer.png)

## What was held fixed?

Start with the same small decoder after 512 updates. Split the vocabulary by whether each token has appeared in the prefix. Keep the baseline probability of each group fixed. Within a group, a positive multiplier can make the leading candidates more or less likely without changing their order. A change in the overall top choice can still come from competition between groups.

The calibrated baseline uses one conditional temperature. The reader fits two affine maps on 14 features to imitate the multiplier that best matches a feedback-trained decoder in forward KL. Only baseline features are needed at inference. The direct control uses the same features, standardization, 128 calibration abstracts, slope penalty 0.01 and clipping to [0.25, 2]. It takes one Newton step from a unit multiplier using the observed tokens. This changes the objective and the training targets together. The feedback and projected-scale comparisons use the second decoder at evaluation. Constants retain each reader's intercept. Shifts rotate adjustments by one article at the same position and group.

## Frozen tests

Positive values save millinats per target. Each comparison required a mean of at least 1, a positive simultaneous lower bound and at least 13 favorable starts out of 16. The first three determine context-specific transfer. A claim against direct fitting also requires the fourth. The last four jointly test whether scale carries a majority of the feedback gain under this intervention.

| Comparison | Saving | Simultaneous 95% interval | Starts | Pass | Saving on 83 articles |
|---|---:|---:|---:|---|---:|
| Reader vs calibrated baseline | 3.112 | 2.544 to 3.836 | 16 | Yes | 3.154 |
| Reader vs constants | 1.739 | 1.297 to 2.216 | 16 | Yes | 1.708 |
| Reader vs shifted reader | 1.972 | 1.481 to 2.461 | 16 | Yes | 1.939 |
| Reader vs direct labels | -18.696 | -30.371 to -8.066 | 0 | No | -19.551 |
| Direct labels vs baseline | 21.808 | 10.727 to 34.079 | 16 | Yes | 22.705 |
| Feedback vs baseline | 4.882 | 2.699 to 7.030 | 16 | Yes | 4.915 |
| Projected scale vs baseline | 4.501 | 3.653 to 5.590 | 16 | Yes | 4.578 |
| Projected vs shifted scale | 4.197 | 3.288 to 5.107 | 16 | Yes | 4.143 |
| Scale gain beyond half the feedback gain | 2.060 | 0.903 to 3.297 | 16 | Yes | 2.120 |

## Ordinary next-token metrics

Perplexity is the exponential of pooled mean negative log probability. Accuracy and reciprocal rank use the full vocabulary. These scores preserve raw group probabilities even for feedback. They describe this particular conditional edit.

| Method | Loss (nats) | Perplexity | Accuracy | MRR | Brier |
|---|---:|---:|---:|---:|---:|
| Raw | 5.60951 | 273.011 | 11.182% | 0.18668 | 0.96934 |
| Calibrated | 5.44209 | 230.924 | 11.285% | 0.18799 | 0.95583 |
| Reader | 5.43898 | 230.206 | 11.287% | 0.18801 | 0.95579 |
| Constants | 5.44071 | 230.607 | 11.283% | 0.18795 | 0.95582 |
| Shifted | 5.44095 | 230.661 | 11.283% | 0.18798 | 0.95584 |
| Direct labels | 5.42028 | 225.942 | 11.063% | 0.18453 | 0.95819 |
| Feedback | 5.43721 | 229.799 | 11.326% | 0.18846 | 0.95543 |

The reader changed the calibrated top choice on 0.189% of decisions. Seen tokens contributed 1.442 and new tokens 1.670 millinats of savings per total target. Contributions use the full denominator.

## Evidence and limits

We screened 678 dated files from [rOpenSci](https://github.com/ropensci/roweb3/tree/3285d75d3ee022be206f38113d71b5c587cb4e24). The frozen selection retained 89 prefixes × 150 targets across 42 calendar quarters. Six shared shorter sequences of 8–12 pieces with fitting streams. We retained them for the primary comparison and repeated the analysis without them. The screen cannot exclude unknown author aliases or overlaps outside the checked histories.

Each start averages the four combinations of dot or radial queries and hard or smoothed training. We resampled starts and 74 connected author or text groups jointly, with 50,000 draws and Bonferroni adjustment over the nine comparisons. The 83-article check is a sensitivity analysis. All 32 state files passed replay checks across 25 single-GPU jobs (3,328 allocated GPU seconds). An independent calculation checked all 18 rows. Results concern one external publisher, small models and short prefixes. They do not establish an architectural advantage for KAM.

[Comparisons](gates.csv) · [Full metrics](metrics.csv) · [Group contributions](detail.csv) · [Earlier Kubernetes study](../calibrated-history/)
