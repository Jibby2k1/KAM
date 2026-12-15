# Giving confidence a separate adjustment at every word

We let the original model copy as much of the [length reset](../length-calibration/README.md) as possible without changing the ranking of any words. It could set a different positive score multiplier at every position using both models’ predictions, never the correct answer.

**The reset still beat its confidence-only copy on six of eight external comparisons.** All four Kubernetes variants and the two uncentered Europe PMC variants passed. Keeping only the part of the change left after subtracting the confidence adjustment also helped in these six. Neither explanation cleared our requirement of all eight. We are closing this scale investigation without recommending an architecture change.

![Confidence imitation, remaining change and extra gain](prefix.png)

## Where did the gains come from?

| Sample | Savings from confidence alone | Extra from full reset | Savings from full reset | Strict switches to another wrong answer |
|---|---:|---:|---:|---:|
| Europe PMC | +0.0349 | +0.0913 | +0.1262 | 4,902 of 5,326 |
| Kubernetes | +0.0048 | +0.2249 | +0.2297 | 1,987 of 2,128 |
| Reuters | −0.0283 | +0.0298 | +0.0016 | 10,705 of 13,843 |
| BillSum | +0.0069 | −0.0217 | −0.0149 | 6,489 of 8,757 |

Positive entries are reductions in log loss in millinats per token averaged over four variants. The small discrepancy in the Reuters sum is rounding. The confidence-only change hurt on all four Reuters variants. Using the previous word’s multiplier instead hurt even more on Reuters. That timing control favors the current multiplier there, although neither helped relative to the original model.

The full reset saved only about 0.023% in perplexity on Kubernetes. For random uncentered directions on that sample the extra saving over the confidence-only copy was 0.2468 [0.1536, 0.3466] millinats. On centered random Europe PMC the corresponding estimate was 0.0641 [−0.0287, 0.1440]. We cannot conclude the difference is zero.

On Europe PMC the reset rescued 230 guesses and spoiled 194. On Kubernetes it rescued 67 and spoiled 74. Loss can improve while accuracy falls, because the correct word can gain probability without taking first place. These counts pool repeated model evaluations. They do not identify how much of the log-loss change occurred on those particular positions.

## The best confidence-only copy

Let x be the original next-token scores and y the scores after restoring the initial lengths of the two directions in each learned plane. Call their softmax distributions X and Y. For each prefix choose a positive multiplier β so that B = softmax(βx) matches Y’s expected value of x.

    ∑ᵢ Bᵢ xᵢ = ∑ᵢ Yᵢ xᵢ

This is the stationary condition for minimizing KL(Y ‖ B). The derivative of the expected score with respect to β is the variance of x under B, so an interior solution is optimal. Since β is positive, it preserves the entire token ranking. This gives the confidence explanation substantial freedom. It can use both predictors at the current prefix. It never sees the next token. It is a diagnostic, not a cheaper prediction method.

The forward divergence separates exactly.

    KL(Y ‖ X) = KL(Y ‖ B) + KL(B ‖ X)

The [earlier proof](../length-calibration/Temperature.lean) applies separately at every position. We verified the split numerically. The first term measures what even that flexible confidence adjustment missed. It has no information about which word should come next.

## Why the two parts need not add up

Write R = softmax(y − (β−1)x). That keeps the edit’s residual change to logits while removing the multiplier. It need not keep the original entropy. The two changes sum exactly before softmax.

After normalization, for any candidate word i,

    Yᵢ = Bᵢ Rᵢ / (Xᵢ Z)     where Z = ∑ⱼ Bⱼ Rⱼ / Xⱼ.

Write ℓ for the negative log probability of a fixed answer. The interaction of the two edits is

    ℓ(X) + ℓ(Y) − ℓ(B) − ℓ(R) = log Z.

The answer cancels. Equivalently Z−1 is the covariance under X of B/X and R/X. When both edits lift the same tokens relative to X, a positive covariance makes the sum of their individual savings larger than their combined saving. This fact holds even for a wrong answer. [Three Lean lemmas](Interaction.lean) establish the normalizer, the answer-independent identity and the centered sum for the stated product relation. [Axiom audit](Interaction.log)

For example take X = (0.6, 0.4), B = (0.75, 0.25) and R = (0.4, 0.6). Here Z = 0.875 and Y = (4/7, 3/7). The first answer loses probability, the second gains it, yet the interaction is log(0.875) for both. This arithmetic example illustrates the product rule for arbitrary component edits. With only two distinct scores the optimal positive temperature fit would itself match any distribution with the same strict ranking.

We also checked a second identity on every window. For the actual answer distribution a and logit change d, the saving is

    (a − X) · d − KL(X ‖ edited).

The first term measures movement toward the right answer. It adds across the two parts. The reverse KL costs account for the entire interaction. [Earlier derivation](../length-calibration/Payoff.lean)
## Controls and limits

We replayed the [length reset study](../length-calibration/README.md) at update 512 in small two-block decoders. Both attention blocks changed together. All 16 starts for each of the four variants reproduced the archived model and optimizer digests, training losses, evaluation scores and counts of ties and winner changes. A suffix substitution left earlier predictions unchanged in the first batch of every sample, start and variant. The solvers used double precision after the decoder produced its logits.

A lag control L uses the previous position’s fitted multiplier on the current logits, with 1 at the first position. It checks timing, though nearby positions can share information. The samples were already opened. We used 150 predictions per window. Each token appears in 64 model evaluations. We resampled starts and groups independently with the same weights across interventions, using six journals for 256 Europe PMC windows, 82 groups for 100 Kubernetes windows, and 512 windows each for Reuters and BillSum. Six journals limit uncertainty estimates. The decision rule required a Bonferroni-adjusted 95% interval excluding zero in 100,000 paired bootstrap draws over 128 comparisons, plus agreement in at least 13 starts. A second implementation recomputed the intervals.

Our broad confidence criterion required reliable gains for B over both X and L and all B−Y intervals inside ±0.1 millinat per token across the eight external comparisons. Our broad residual criterion required reliable gains for Y over B and for R over X in all eight. Neither criterion by itself qualifies a model for deployment.

[Loss and perplexity](means.csv) · [Adjusted tests](gates.csv) · [Top choices](winners.csv) · [Geometry](geometry.csv) · [Same-window comparison](paired.csv) · [Positions](position.csv) · [Chart](plot.py). A positive loss difference A−B favors B. X is original, Y reset, B fitted confidence, R residual and L lag. Alignment, cost and gain in the score file are in millionths of a nat per target. Winner categories exclude ties in either prediction. The last two columns of the winner file count correct predictions on tied rows under reset and original respectively.

25 single-L4 jobs used 787 allocated GPU seconds across Joel Harley and SPS. The paired global and local fits agreed on the original divergence over all 4,096 sampled model-windows, and the prefix fit never left higher mean divergence on any of those windows. [Diagnostic code](inspect_row.py) · [Solver](row.py) · [Numerical identity test](identity.py)
