# Predicting that memory has the token

When the combined predictor lost ground on the Census articles, much of the loss came from assigning too little probability to the possibility that memory could emit the correct token. Calibrating that probability directly recovers more than changing the overall mixture weight. The relative probabilities of tokens within either set stay fixed.

![Before and after membership calibration, showing the support-probability term and conditional-token term of next-token log loss.](../demo/output-support-calibration.png)

## Two decisions in the same prediction

Let $S$ be the set of tokens the fixed copy memory can emit, and let $h=q(S)$ be the probability the combined model gives that set. The log loss splits into the cost of predicting whether the target lies in $S$ and the cost of predicting which token it is within the observed set. This gives a direct interpretation of an error in the model’s allocation of probability.

We compared two ways to change the same frozen predictions. A scalar multiplier changes how much the native model and the copy distribution contribute. It can change both membership and the relative probabilities of tokens that memory emits. The membership correction adds one constant to the log odds of $h$. It redistributes total probability between the two sets and preserves the conditional probabilities inside each. When copy memory is empty, the original output stays unchanged. Lean verifies the loss split, the exact log-loss effect of the log-odds shift, and why scalar blending alone leaves relative probabilities among unseen tokens unchanged. [Lean results](OutputSupport.lean) · [Axiom audit](output-support-axioms.txt)

## Controls and results

Use the four frozen distinct-data warm endpoints and three seeds from the prior continuation. All calibration uses 80 web hosts that were excluded from the optimizer pilot. A different 80 hosts supply 9,624 held web targets. The Census panel of 39,581 targets is reopened for explanation. The eight-scale grid selects the original weight for every seed and endpoint. A continuous optimization over the same bounds selects weights from 0.969 to 1.053 times the original. The membership intercepts are +0.089 to +0.199 log-odds units, fitted separately at each frozen endpoint. [Fixed-grid audit](OUTPUT_SUPPORT_GRID_RESULTS.json) · [Complete continuous and transfer scores](OUTPUT_SUPPORT_CONTINUOUS_RESULTS.json)

| Panel | Starting history | Original active credit gain | After continuous copy scaling | After membership correction |
|---|---|---:|---:|---:|
| Held web | Ordinary | +0.626 [−0.936, 2.202] | +0.566 [−1.010, 2.140] | +1.819 [0.307, 3.364] |
| Held web | Floor | −0.508 [−1.876, 0.933] | −0.534 [−1.912, 0.913] | +0.610 [−0.714, 1.988] |
| Reopened Census | Ordinary | −0.795 [−1.763, 0.306] | −0.971 [−1.980, 0.167] | +1.339 [0.687, 2.098] |
| Reopened Census | Floor | −1.369 [−2.221, −0.417] | −1.464 [−2.336, −0.492] | +0.553 [−0.037, 1.215] |

Gains are millinats per target, comparing floor versus ordinary continuation at the same starting history after applying the named calibration to both. Pairing shares hosts for web and dates for Census across the three fixed seeds. The correction improves the credit contrast on held web by **+1.192 [0.774, 1.618]** and **+1.118 [0.723, 1.523]**. Both clear the positive interaction and active noninferiority checks. On Census the improvement in the credit contrast is **+2.134 [1.666, 2.546]** and **+1.922 [1.490, 2.301]**. Before correction, the Census membership term accounts for **−1.485** and **−1.641** millinats, while the within-subset terms are **+0.690** and **+0.272**. The exact correction leaves these within-subset terms unchanged. The grid and continuous arrays 55236099 and 55236191 completed on HPG RTX GPUs, with no Bala reservations.

The membership fit has an explicit information geometry. For an observed membership indicator $z$, the derivative of the log loss with respect to the added log odds is $h-z$. Its second derivative is $h(1-h)$, which also equals the model Fisher for this scalar Bernoulli distribution. The fit can therefore solve a monotone one-dimensional equation without estimating curvature from squared training gradients. Lean checks that the scalar Fisher is always between 0 and 1/4.

## Independent technical prose

Before scoring the NIST source, we froze the exact offsets, continuous copy multipliers, and all four endpoints. The held tape retained **21,946 next-token targets from 21 articles on 21 publication dates** after overlap checks against the training data, web development, and previously opened court and Census inputs. We reserved 64 articles by hash from the official 2026 archive. Forty-three failed the fixed substantive-prose rule. The other 21 passed the tape audit. All three evaluation tasks completed in HPG array 55236408. [Official NIST archive](https://www.nist.gov/news-events/news-updates/org) · [Tape qualification](OUTPUT_SUPPORT_NIST_SEAL.json)

| Starting history | Original active credit gain | Continuous copy scaling | Membership correction | Gain added by the membership correction |
|---|---:|---:|---:|---:|
| Ordinary | +3.035 [1.845, 4.393] | +2.916 [1.703, 4.301] | +4.299 [3.240, 5.522] | +1.264 [0.862, 1.700] |
| Floor | +2.801 [1.521, 4.211] | +2.747 [1.451, 4.175] | +3.965 [2.839, 5.218] | +1.164 [0.789, 1.571] |

Both corrected comparisons clear the prespecified transfer rule in all three seeds. The original NIST contrast is already positive. The correction extends this gain and makes the membership component more favorable, with the conditional component identical. The Census sign change was a diagnostic on the reopened articles. The independent result supports an improvement in output calibration on technical prose using the small decoder and fixed copy support tested here.
