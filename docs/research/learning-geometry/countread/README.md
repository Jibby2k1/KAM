# A local vote still helps after two-token counts

**Both opened panels passed.** Voting over continuations of the current token captured 87% of the composite gain on Web and 91% on JOSS. Giving extra weight to the longest matching suffix saved another 15.3 and 15.6 millinats per target. The one-token control already uses suffix length to set the vote mass, so this increment isolates the change in weights at fixed mass.

![Composite savings against three alternatives and contributions from hits and misses](gain.png)

| Predictor | Web loss | Web perplexity | JOSS loss | JOSS perplexity |
|---|---:|---:|---:|---:|
| Bare counts B | 3.015732 | 20.404 | 3.260973 | 26.075 |
| One-token C | 2.913016 | 18.412 | 3.100176 | 22.202 |
| Composite M | 2.897673 | 18.132 | 3.084570 | 21.858 |
| Rotated S | 2.923565 | 18.607 | 3.111189 | 22.448 |

We reloaded the exact 2,214,231-byte interpolated Witten–Bell predictor with two preceding tokens and a positive Jeffreys unigram. Each score averages negative natural log probability across every target, including those without matches. Perplexity exponentiates that mean. We scored positions 65 through 128 in each 129-token row, counting from zero, for 98,304 Web and 164,288 JOSS predictions.

C gives one vote to each earlier occurrence of the current token for the token that followed it. M reserves half that distribution and puts the other half on occurrences tied for the longest suffix match up to four tokens. S rotates those selected slots halfway around the chronological candidate list, rounding down. All three take 8% of the probability mass for a one-token match, 30% for longer matches and zero otherwise.

| Loss saved, millinats per target | Web adjusted interval | JOSS adjusted interval |
|---|---:|---:|
| B to M | 118.1 [100.3, 137.4] | 176.4 [158.0, 196.1] |
| B to C | 102.7 [86.8, 120.6] | 160.8 [143.6, 179.6] |
| B to S | 92.2 [76.7, 109.6] | 149.8 [133.1, 168.1] |
| C to M | 15.3 [12.4, 18.5] | 15.6 [13.3, 18.0] |
| S to M | 25.9 [22.2, 29.8] | 26.6 [23.6, 29.8] |

All three comparisons to M cleared the registered one-millinat lower bound on each panel. Each of 48,000 paired resamples drew whole hosts (384) or papers (227) with replacement and divided by the actual sampled token count. Linear percentile tails of 0.025/16 target approximate 95% family coverage across ten differences and six slopes. There is no fitted seed variation.

## Where the gains came from

| Contribution per all targets, millinats | Web | JOSS |
|---|---:|---:|
| Hits with C / M / S | 154.0 / 169.3 / 143.4 | 209.9 / 225.5 / 198.9 |
| Active misses with any vote | −51.2 | −49.1 |
| No match | 0 | 0 |
| M on most frequent fitted target | 2.0 | 2.7 |
| M on all other targets | 116.1 | 173.7 |

The final two rows partition the same M gain a second way. The most frequent fitted token made up 34.2% and 30.7% of targets but under 2% of the gain in either panel. This describes target identity only. The token may also occur in the context.

All votes retain support on every continuation seen by C. On 30,424 Web and 50,416 JOSS active misses they assign the target zero vote probability, costing exactly −log(1−a) at mass a. The 44,914 and 78,993 inactive targets cost nothing. All differences among votes therefore arise on the 22,966 and 34,879 hits.

Scaling a by s gives savings log(1+s d) where d = a(v/p−1), v is vote probability and p is bare probability. The second derivative is −d²/(1+s d)². All six mean slopes at zero had positive adjusted lower bounds. Very small p can dominate this derivative, so the finite changes above are the relevant sizes. No vote harmed overall and no scale was selected.

The earlier depth sweep on these same panels informed the choice of two tokens. Intervals condition on that choice and the fitted model. This diagnostic establishes neither independent generalization nor a learned retrieval mechanism. See the [frozen protocol](PROTOCOL.md) and [aggregate results](aggregate.json) for exact values, slopes and descriptive partitions.

## Verification

Run [the public aggregate checks](../check_readers.py) with NumPy to reconcile scores, sample sizes and contributions. The [paired bootstrap check](verify.py) requires the private group sums. The [scoring script](score.py) reads the [packed count implementation](../packed/model.py) from its original input directory. The published records exclude text, per-row forecasts and the trained count tables.
