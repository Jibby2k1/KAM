# Why scrambling the evidence can exaggerate the gain

A model can beat a random guess for two reasons. It may find the right evidence, and its rival may be hurt by making a noisy prediction. The [fresh Web comparison](../freshhosts/README.md) and [historical replication](../historical/README.md) let us measure both terms exactly for two specific random controls.

![One-token and randomized control gaps on the same two panels](controls.svg)

## A worked example

Suppose two equally likely rotations give the true token probabilities 0.25 and 0.75. Their average forecast gives it probability 0.50. Picking one at random costs an extra log(4/3)/2 ≈ 0.144 nats on average, even though the mean probability stays exactly the same. Log loss penalizes a low probability especially strongly.

## What stays fixed?

Take all n earlier occurrences of the final symbol. The simple lookup C uses the empirical distribution of their continuations. The composite M gives half that vote to the k slots tied for the longest match. The base predictor, prefix, token vocabulary and memory share a are identical. Even C uses the longest match depth to set a.

Randomly rotate those k slots together by one of the n possible offsets, including zero. Each slot is selected by exactly k shifts. Alternatively draw k slots uniformly without replacement. Again, each slot is selected with probability k/n. In either case, for any target with h supporting slots, the expected number selected is kh/n. The second control's count follows a hypergeometric distribution. We integrated over each entire distribution without sampling the vote.

Write R for the random forecast, after mixing with the base model, and C and M for the corresponding final forecasts. For observed token y the mean of R(y) is C(y). The expected log-loss gap splits exactly into

    E[log M(y) − log R(y)]
      = log M(y) − log C(y)
      + log C(y) − E[log R(y)].

The first line on the right measures what changes when the reader favors longer matches. The second is nonnegative by concavity of log. It also equals the KL divergence from the original distribution over random assignments to the distribution obtained by weighting each assignment by R(y)/C(y). This holds per realized target and does not establish mutual information about a latent cause.

## Results

Each entry uses millinats per **all** targets on the indicated panel. Positive numbers favor the composite.

| Comparison | Web, 98,304 | Historical, 40,640 |
|---|---:|---:|
| One-token to composite | 15.01 | 6.56 |
| Extra cost of random rotation | 8.76 | 6.84 |
| Random rotation to composite | 23.78 | 13.41 |
| Random subset to composite | 23.74 | 13.40 |
| Original fixed half-turn to composite | 25.96 | 13.82 |

Random variation accounted for 36.9% and 51.0% of the expected rotation gaps. On Web, the variation penalty minus the targeting gain was −6.25 [−8.02, −4.58]. In historical messages the difference was +0.28 [−2.07, +2.55]. Either contribution could be larger in the historical population. The original fixed half-turn was worse than the average shift by 2.19 [1.61, 2.75] on Web and 0.42 [−0.22, 1.09] historically. The identity for uniform randomization does not apply to a single fixed shift.

Only 4,073 Web and 1,591 historical labels admitted a change under these controls. A unique longest match supplied 11.45 and 4.95 millinats of the respective targeting gains. The rest came from tied longest matches. These are contributions divided by the full panel size.

This is a [post hoc analysis](PLAN.md) of opened scores. The intervals here are nominal paired percentiles from 12,000 resamples of whole hosts or surname groups. The original decisions use their own multiplicity adjustments. Randomization is an analytical control, with no new model training. The main evidence for extra predictive value comes from comparison to the simple lookup.

[Estimates and partitions](aggregate.json) · [Exact integration](measure.py) · [Independent circular correlation and probability check](cross.py) · [Figure script](plot.py)

The original scoring scripts require the private tapes, sealed inputs and saved predictor. The figure rebuilds from aggregates. The exact calculation matched the original four mean losses within 0.000000001 nats and the randomization terms agreed within 0.0000000001 millinats.
