# The learned curves earned a small advantage on familiar text

Could we reproduce the useful part of the learned query correction with a matrix and a bias? We fitted that replacement directly to each frozen model's queries. Keeping the learned curves helped on Reuters and BillSum in **every one of 16 starts**, across four model variants and three fitted replacements. On Europe PMC and Kubernetes the effect remained unresolved.

![Paired savings against three fitted affine replacements](fits.png)

## How large was it?

The table shows millinats saved per predicted token relative to a full-head affine fit on training sample A. Positive values favor keeping the curve. One millinat corresponds to roughly 0.1% lower perplexity.

| Initialization and training | Reuters | BillSum | Europe PMC | Kubernetes |
|---|---:|---:|---:|---:|
| Random perpendicular | +0.460 | +0.495 | +0.053 | −0.019 |
| Random perpendicular, centered | +0.800 | +0.675 | +0.065 | −0.003 |
| Diagonal | +0.442 | +0.499 | +0.037 | +0.001 |
| Diagonal, centered | +0.758 | +0.689 | +0.064 | +0.055 |

For example, random perpendicular on Reuters saved 0.460 [0.278, 0.689]. All eight familiar variant-by-panel comparisons passed the three-control sign rule. None cleared one millinat on all three estimates. None of the eight external comparisons passed in either direction. All 24 external adjusted intervals lay inside −0.636 to +0.586 millinats. This is a descriptive range of interval endpoints on these panels. Six journals limit inference about broader scientific text.

## The geometric change was substantial

Fit a matrix and bias to predict each head's learned correction from its own 32 query coordinates. Test that approximation on another batch of training windows. Relative to variation around the second batch's own mean, **67.6–69.7%** of squared variation in the first block and **46.2–54.6%** in the second remained unexplained across the four variant means. A large difference in query space translated into a small difference in prediction. [Which query movements affect attention?](../key-metric/)

The [earlier constant-shift test](../mean-query/) asked if the input mattered. Here we asked how much the trained predictor loses when we approximate its response by an affine function. On Europe PMC the affine fit itself hurt relative to the training-sample constant in all four variants. The loss there cannot simply be blamed on the bends.

## Design and limits

Freeze the two-block decoder at update 512. In each block, observe the original input queries and learned correction vectors, with no answer labels in the fit. Use least squares on 256 training windows (A), either per coordinate pair or per full head. Repeat the head fit on the next 256 windows (B). There were no duplicate token windows within or between A and B in any start. Both were used during training. Replace both blocks at once so that the second receives the edited first block. A fourth comparison tests the full-head fit against an intercept alone.

[Derivation and five Lean results](DERIVATION.md) show how to absorb the affine replacement into the query projection and why moving a constant across the branch boundary preserves the fitting problem. Least squares minimizes a query-space error. Another affine predictor optimized for token loss could perform better. This experiment does not demonstrate a win over independently trained dot attention or identify a unique nonlinear mechanism.

All four panels were previously examined. The 25 HPG L4 jobs used 472 GPU-seconds on Joel Harley (14) and SPS (11). All 32 bundles reproduced their parent records for the original and centered models, excluding timing. Independent analysis reproduced all 64 comparisons, using 50,000 paired bootstrap draws over starts and six journals, 82 Kubernetes groups or familiar-source windows. Direction requires a Bonferroni-adjusted 95% interval excluding zero and 13 of 16 agreeing starts. External transfer required both external panels.

[Loss, perplexity and accuracy](metrics.csv) · [Contrasts and intervals](gates.csv) · [Residual squared fractions](energy.csv) · [Plot](plot.py). CSV losses use nats. O and P denote random perpendicular and diagonal, N and C original and centered. Head and second mean full-head fits on A and B.
