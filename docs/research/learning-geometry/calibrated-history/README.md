# A reader can learn part of the confidence correction

We asked two questions on 100 previously examined Kubernetes articles. How much of the feedback model's gain survives when we change confidence alone? Can a small reader predict this change from the baseline decoder?

**Both tests passed on these articles.** After individual calibration, a scale chosen using both decoders saved 6.22 millinats per target. The feedback decoder saved 9.18. A reader using only the baseline at inference saved 4.41. These are about 68% and 48% of the conditional gain, respectively. They describe a small absolute effect. The reader's equivalent perplexity reduction with group probabilities held fixed is about 0.44%.

![Conditional savings after calibration](after.png)

## Why did the earlier figure say 97%?

[Earlier work](../history-transfer/README.md) projected a raw logit change onto the original logits in a local metric. Here each decoder first gets its own global temperature fitted on separate abstracts. Then we find the closest distribution at a new scale within each prefix and token group by minimizing forward KL from the feedback model. Both the starting point and the definition of projection changed. The raw and calibrated percentages therefore answer different questions.

## Which comparisons passed?

Positive values are millinats saved per total target. The scale and residual edits each start from the same calibrated baseline. The reader was fitted on abstracts alone. A shifted control exchanges the multiplier with the previous article at the same position and in the same token group, wrapping at the first article.

| Method and comparison | Saving | Simultaneous 95% interval | Favorable starts |
|---|---:|---:|---:|
| Feedback vs baseline | 9.175 | 7.046 to 11.322 | 16 |
| Scale alone vs baseline | 6.223 | 5.181 to 7.337 | 16 |
| Remaining change vs baseline | 2.963 | 1.062 to 4.790 | 15 |
| Reader vs baseline | 4.409 | 3.873 to 4.980 | 16 |
| Scale vs shifted scale | 4.971 | 3.944 to 6.089 | 16 |
| Reader vs constant | 2.112 | 1.726 to 2.502 | 16 |
| Reader vs shifted reader | 2.421 | 1.954 to 2.891 | 16 |
| Scale gain above half the feedback gain | 1.635 | 0.575 to 2.754 | 16 |

The threshold was a mean saving of at least one millinat, a positive simultaneous lower bound and at least 13 favorable starts. The conditional gain was larger for seen tokens in total contribution. They were 25.45% of targets and accounted for 2.63 of the reader's 4.41 millinats saved. The reader's radial-minus-dot gain difference was −0.067 [−0.278, 0.129], exploratory. We have no evidence of a special advantage for radial attention here.

## Predicting well and imitating well are distinct

The projected distribution saved 6.223 millinats on observed text relative to baseline. Only 0.668 would be expected if tokens were drawn from the feedback distribution itself. The remaining 5.555 [4.533, 6.645] is the measured alignment of changes in confidence with the difference between observed and feedback-expected token scores. The two terms add exactly. This decomposition explains a difference in losses. It does not locate a circuit or establish causality in the model's parameters.

[Worked derivation and Lean proofs](proof/README.md) · [Reader and interactive demonstration](../stream-reader/README.md)

## Reproduction and limits

We replayed 16 paired starts across dot and radial queries with hard and smoothed objectives, each for 512 updates. All historical training traces and earlier score arrays matched before analysis. The calibration set consisted of 128 abstract windows. Two ridge fits with 14 standardized baseline features and penalty 0.01 predict the two multipliers, clipped to [0.25, 2]. The finite projection searched [0, 16] with 35 bisections. There were no observed endpoint hits. The residual edit subtracts the projected scale change from feedback logits. Its loss interaction with scale was −0.010 millinats.

The 100 articles supply 15,000 targets in 82 author or text components. The eight contrasts were fixed for this follow-up on an opened dataset. Intervals use 50,000 paired draws across starts and components, with Bonferroni correction. The separate decomposition family also uses eight contrasts. Independent aggregation reproduced all primary estimates, intervals and decisions. The 25 HPG L4 jobs used 3,303 GPU seconds.

[All contrasts](gates.csv) · [Conditional losses and divergences](measures.csv) · [Decomposition](account.csv) · [Exploratory intervals](alignment.csv)

The measures file labels the previously examined Kubernetes set fresh to match its original identifier. Quantities for seen and new are contributions per total target. Rows labeled dev are descriptive abstract checks. No new-publisher claim follows from this replay.
