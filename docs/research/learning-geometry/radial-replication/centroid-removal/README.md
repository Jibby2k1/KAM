# Can removing source differences improve transfer?

Removing three of 192 hidden directions improved predictions on arXiv and hurt them on XSum across all nine starts for both decoder families. The removal equalized the four training sources’ hidden averages exactly in theory and to numerical precision in all 90 fits. Refitting after removal failed to beat simple controls consistently on omitted sources. Neither method qualified as a general correction.

![How removing the centroid component changes starting trust](centroids.png)

## Same operation, opposite consequences

In the [prefix study](../prefix-trust/README.md), a decoder used the first 32 tokens to decide how much weight to give a predictor that reads the hidden state. It then updated that weight after each of the next 119 observed tokens. The starting decision appeared to depend heavily on the source. Here we ask what happens when we remove the geometric differences between training source averages before making that decision.

In each fold we omitted a different source. On arXiv, removing the three directions saved **0.453** bits per 1,000 scored bytes for dot (adjusted interval 0.212 to 0.745) and **0.746** for radial (0.434 to 1.160). On XSum the same procedure cost **0.881** for dot (0.544 to 1.300) and **0.938** for radial (0.657 to 1.257). The projection itself changes across folds. These are two separate tests of a common procedure.

An improvement over the intact predictor can still leave a worse model than a simple control. On arXiv, removing the directions cost 0.129 for dot and 0.109 for radial relative to using only the prefix rare count and earlier prediction evidence. Across the five sources, neither architecture met the advancement rule for removal or refitting.

## What exactly disappears?

Fit on three quarters of each of the four available sources. Standardize and clip the features using fit statistics. Subtract the pooled hidden mean and whiten the 192 coordinates with the inverse square root of the covariance plus 0.01 times the identity. Find the span of the four transformed source centers. Their weighted sum is zero, so at most three independent directions remain. We measured three in every fit.

In whitened coordinates, write each point as $x=Px+(I-P)x$, where $P$ projects onto that span. Drop $Px$ and map back. Each fit source now has the same hidden mean. [The Lean proof](proof.md) shows that any linear removal equalizing these means must remove a space containing their differences. The theorem addresses the means. The retained coordinates can still encode source identity through variation, and the two unedited prefix features can still separate sources.

The plot shows contributions to the starting log odds from the two parts of the hidden vector. The intercept, pooled mean, count and prefix evidence are left outside the plot. Moving horizontally to zero removes the centroid contribution. The observed log odds can still change with the remaining coordinates. We restored the removed component and recovered the original input and logit in every fit.

## Is the effect specific to individual documents?

A random rank-three projection removes much less of the logit. For dot on XSum the root mean square change was 2.050 for the source directions versus 0.312 across 64 random projections. To control for the distribution of the change, we also tried restoring the scalar contribution from every possible donor in the same omitted source and averaged the resulting losses. This equals the expected loss of a uniformly random permutation, including possible self-matches.

| Omitted source | Model | Restore mean | Add shuffled variation | Restore correct pairing | Total restoration |
|---|---|---:|---:|---:|---:|
| XSum | Dot | +0.975 | −0.091 | −0.002 | +0.881 |
| XSum | Radial | +1.064 | −0.124 | −0.001 | +0.938 |
| arXiv | Dot | −0.418 | −0.133 | +0.097 | −0.453 |
| arXiv | Radial | −0.682 | −0.148 | +0.083 | −0.746 |

These are successive changes in bits saved per 1,000 bytes. Restoration reverses the sign of removal. Rounding can affect sums. The source-wide offset explains most of the reversal. On arXiv the correct pairing recovered some of the loss. On XSum its point contribution was near zero. This [exploratory accounting](parts.csv) uses the omitted collection as a whole, so it cannot serve as a method for predicting from a single document.

## Controls and uncertainty

All five sources had been examined before. Each fold excluded its evaluation source from fitting the trust head, selecting its penalty and estimating the projection. The decoder and the two underlying predictors stayed frozen. The other sources’ final quarters selected the penalty. The original and refitted heads used identical candidate penalties and a constant fallback.

H is the intact predictor. D removes the three directions with H fixed. R removes random directions of the same rank and averages log gains. O retains only the centroid component about the pooled mean. T learns a new readout after removal. E learns from just the count and likelihood evidence. B carries forward prefix evidence without fitting. Positive values in the comparison table favor the first arm. We resampled nine starts and blocks of 32 windows jointly across arms with 180,000 draws and Bonferroni adjustment over 70 tests. A win requires a positive lower bound and at least eight favorable starts. The [protocol](PLAN.md) specifies the full decision.

[All scores and stability](scores.csv) · [Intervals](tests.csv) · [Validation slopes](slopes.csv) · [Independent replay](independent.log) · [Exploratory restoration slider data](curves.csv). The slope columns measure the local effect of adding the indicated component at a source-specific constant prior learned on the fit portion, in nats per validation window. Reproduction requires private archived decoder outputs.

## Paired savings per 1,000 bytes

| Source | Model | D−H | D−R | D−E | T−H | T−E | T−B | O−H |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Reuters | dot | +0.038 | +0.037 | +0.017 | +0.029 | +0.007 | -0.777 | +0.006 |
| Reviews | dot | +0.050 | +0.048 | +0.086 | -0.015 | +0.020 | -0.440 | -0.022 |
| XSum | dot | -0.881 | -0.866 | -0.644 | -0.268 | -0.030 | +1.666 | +0.070 |
| arXiv | dot | +0.453 | +0.459 | -0.129 | +0.567 | -0.016 | +0.530 | +0.151 |
| C4 | dot | -0.149 | -0.144 | -0.297 | +0.109 | -0.039 | +0.770 | +0.016 |
| Reuters | radial | +0.048 | +0.047 | +0.031 | +0.036 | +0.020 | -0.662 | +0.002 |
| Reviews | radial | +0.061 | +0.059 | +0.098 | -0.001 | +0.036 | -0.574 | -0.023 |
| XSum | radial | -0.938 | -0.924 | -0.703 | -0.340 | -0.105 | +1.551 | +0.077 |
| arXiv | radial | +0.746 | +0.746 | -0.109 | +0.830 | -0.025 | +0.494 | +0.072 |
| C4 | radial | -0.252 | -0.247 | -0.435 | +0.136 | -0.047 | +0.785 | +0.040 |
