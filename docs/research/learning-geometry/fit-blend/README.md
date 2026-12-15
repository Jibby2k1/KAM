# When the direction helps but the full step hurts

On [small samples](../fit-variation/), fitting query corrections to match attention gave worse results on other windows than ordinary regression. That leaves two possibilities. The new fit could point the wrong way, or it could move too far. Start with the ordinary map. Keep only a fraction of the change toward the attention fit.

![Chosen weights and evaluation gains over ordinary regression](blend.png)

All 16 starts improved on **both** endpoints for all three sample layouts on separate evaluation windows. The full attention fit itself lost to ordinary regression on average in each layout. This is an internal attention measurement in the first head after one update.

| Windows × prefixes per window | Mean attention weight | Saving vs ordinary, adjusted 95% | Saving vs full attention fit |
|---|---:|---:|---:|
| 16 × 15 | 5.41% | 0.128 [0.073, 0.214] | 39.859 |
| 240 × 1 | 5.15% | 0.099 [0.066, 0.131] | 38.809 |
| 240 × 15 | 44.09% | 0.938 [0.723, 1.339] | 1.851 |

Savings are **trillionths of a nat** of attention KL per prefix. For the largest fit the gain over ordinary was 0.37% of the original imitation error. A fixed half step saved 0.906 in the same units, close to 0.938. The full fit's mean loss on this check set was 0.913 above ordinary. On the earlier set its difference was unresolved. Tiny endpoint differences can vary across samples.

## How to choose the fraction

Let a be the score error of the ordinary fit relative to the teacher, and d the change toward the attention fit. Center each over keys using the teacher attention. For a fraction t the new error is a + t d. Using half its mean square as a local approximation to KL gives

    approximate saving(t) = b t − h t² / 2
    b = −mean(a d)       h = mean(d²).

The means average keys with teacher probabilities, then prefixes and individual fits equally. When h is positive, choose b/h clipped to [0, 1] on calibration data. For example if b is 4 and h is 80, the best fraction is 5%. Its approximate saving is 0.1. Taking the whole step loses 36. The [four Lean statements](Shrink.lean) prove the square completion, unrestricted optimum, endpoint reversal under 0 < 2b < h and positive-step threshold. [Axiom audit](Shrink.log).

We evaluated the chosen fractions using exact KL. For each fixed prefix, write p for teacher attention, q for the ordinary fit and qₜ for the interpolated map. The exact saving equals t times the dot product of p − q with d, minus KL(q ‖ qₜ). The derivative at zero was positive on average in all 16 starts per layout. The second term is the cost of moving. We checked this identity directly. The quadratic optimum need not minimize exact KL.

## Is individual calibration useful?

In a descriptive check on the largest fit, using the average fraction from the other 15 starts saved 0.939 trillionths of a nat over ordinary regression. The individually calibrated map beat that shared estimate in only four starts out of 16. The evidence supports moving partway toward the attention fit here. It does not demonstrate a need for separate calibration per start.

We also changed the map in the decoder and scored the next token. In this follow-up the calibrated fit saved 0.94 **billionths** of a nat per token over ordinary regression and lost to a fixed half step in 11 of 16 starts. Even the full attention fit, which had worse attention KL, had a slightly lower mean token loss than calibration. No meaningful token advantage follows.

## Audit

This is the same first-head CPU diagnostic after one update, with the second block's readout still zero. Of 4,096 windows we excluded all used for the gradient, fitting or evaluation in the preceding sample-size experiment across any start. Of the 1,221 remaining, we drew separate sets of 128 windows for calibration and 128 for evaluation, all from the same previously studied training corpus. Each set supplied 1,920 prefixes. We fitted one fraction per layout per start. We averaged individual-map scores inside each start.

We independently recovered the calibration optimum from three quadratic values, checked 12 comparisons with 100,000 paired draws over starts at fixed windows and a 95% Bonferroni adjustment, and required 13 agreeing signs. Descriptive half steps, weights from other starts and token results were outside that family. The decoder check verified restoration and two token-loss formulas.

[Summary](summary.csv) · [Individual starts](points.csv) · [Intervals](tests.csv) · [Token results](tokens.csv) · [Plot](plot.py). Internal savings in the first three files use trillionths of a nat. Token NLL uses nats and changes from ordinary use billionths.
