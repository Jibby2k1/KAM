# Which part of a copy prediction improved?

A reader decides how much probability to put on tokens in memory. It also chooses how to distribute probability within memory and among all remaining tokens. Measuring loss on hits and misses alone cannot tell us which decision changed.

[Lean proof](SupportSplit.lean) · [Compiler and axiom audit](SupportSplit.audit)

## Identical scores can hide opposite changes

Suppose the measured labels include one token inside the support and one outside. Each side also contains a second token that takes the remaining conditional probability. The table gives the probabilities of the two measured tokens.

| Forecast | Mass inside, M | Conditional on hit, A | Conditional on miss, B | Hit target, MA | Miss target, (1−M)B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | ½ | ½ | ½ | 0.25 | 0.25 |
| Raise membership | ⅗ | ½ | ½ | 0.30 | 0.20 |
| Lower membership | ⅖ | ¾ | ⅓ | 0.30 | 0.20 |

The two changes have identical measured gains on both targets. The first raises membership. The second lowers it, yet raises the hit target’s conditional probability enough to compensate. Lean checks this counterexample in `reversal`.

## What the crossed experiment measures

Fix the same visible support for both forecasts in each context. Let $H$ indicate that the observed token is inside. Let $E$ be $M$ on a hit and $1-M$ on a miss. Write $\Delta\log$ for the new log probability minus the old one. Positive gain means lower negative log likelihood.

$$
\Delta\log P(y)=\Delta\log E+H\,\Delta\log A(y)+(1-H)\,\Delta\log B(y).
$$

These are the `binary`, `inside` and `outside` contributions. Choose any subset of the three new factors and the corresponding terms add exactly. The other terms disappear. Normalized conditionals on disjoint sides preserve total probability when combined with any valid membership mass.

For nonnegative observation weights summing to one, let $r=\mathbb E[H]$ be the **observed hit rate**. The finite weighted gain in `observed_split` is

$$
\mathbb E[\Delta\log E]+r\,\mathbb E[\Delta\log A(y)\mid H=1]+(1-r)\,\mathbb E[\Delta\log B(y)\mid H=0].
$$

Use the observed frequency even when the predicted mass is very different. An empty group contributes zero. With an empty support only the outside token distribution matters. Each observed event and its active conditional must have positive probability under both forecasts. If raw stock weights sum to $Z$, the gain against raw stock equals the gain against normalized stock **minus** $\log Z$.

For normalized finite laws with strictly positive common support at one fixed context, expected log gain is the reduction in KL divergence from the same truth. The divergence splits into the binary membership divergence plus the two conditional divergences weighted by the true hit and miss probabilities. The empirical split across contexts needs no estimate of the true forecast law.

These identities describe the probabilities assigned by the two predictors. They cannot on their own identify a causal effect of the optimizer, establish generalization, or certify the numerical replay.

## Separating the effects on two publishers

![Memory hit probability hurts and conditional prediction inside support helps when changing from stock to the preserving reader](../demo/support-split.png)

On the [two previously scored publishers](ONLINE_FISHER.md#does-the-result-transfer-to-other-publishers), the constrained reader beats stock copying overall. The original hit and miss breakdown suggested that protecting misses might explain the advantage. We can test this interpretation directly. At the same prefix, cross the three forecast components independently, with each supplied by either stock copying or the learned reader trained with full Fisher. This gives eight combinations using exactly the same model parameters, examples and support.

**The better estimate of membership came from stock copying.** Borrowing the native decoder’s total support mass, as the constrained reader does, improves the score on misses. It hurts the aggregate prediction of whether the word is in memory. The learned reader instead wins by assigning better probabilities **among** remembered words. The two effects have opposite signs. The distributions conditional on a miss agree to numerical precision.

| Gain from stock to constrained, millinats per total target | APNIC, 44 dates | DataCite, 31 dates |
| --- | ---: | ---: |
| Which side of the boundary? | −36.590 [−41.343, −32.156] | −51.038 [−67.331, −40.353] |
| Which word, given a hit? | +56.584 [50.716, 63.113] | +65.105 [58.116, 73.097] |
| Which word, given a miss? | ≈ 0 | ≈ 0 |
| Net result | +19.993 [16.054, 24.059] | +14.067 [1.866, 23.385] |

Each term includes the frequency of the corresponding event. The Brier score for membership also favors stock, by 0.01594 on APNIC and 0.02210 on DataCite. The prespecified dominance check asked whether a positive component outweighed the sum of the other two, in all three seeds with a positive paired lower bound on that difference in each publisher. Only the within-memory term passed. Its lead over the other terms together was 93.174 [83.485, 103.927] and 116.143 [99.988, 138.633] millinats.

## A reader with two independent decisions

Keep the stock probability of a hit. Preserve its outside probabilities. Inside, distribute the stock mass according to the learned six-weight head. Neither the membership event nor the next word is supplied to the prediction function. This recombination preserves stock’s miss predictions, which are worse than native’s. It trades that cost for stronger predictions on hits.

| Perplexity at step 128, lower is better | APNIC, 68,510 targets | DataCite, 36,896 targets |
| --- | ---: | ---: |
| Stock | 29.072 | 28.434 |
| Replace hit probability alone | 30.155 | 29.923 |
| Replace within-memory probabilities alone | **27.472** | **26.642** |
| Replace all three components | 28.496 | 28.037 |

For example, on APNIC the within-memory gain is 0.056584 nats per total target. Applying only this change yields $29.072\exp(-0.056584)\approx 27.47$. The original constrained reader spends 0.036590 nats of that improvement on moving the boundary. The gain over the original stock copy reader comes from the changed conditional distribution. How it was trained is a separate [optimizer question](HIT_CURVATURE.md).

The replay reproduced the earlier date-level losses exactly. The maximum per-target identity residual was below $4\times10^{-15}$ nats and the stock normalization adjustment was below $7\times10^{-16}$. Intervals use 4,000 paired draws by publication date per publisher, retaining all three seeds. These are diagnostic recombinations on previously opened evaluation sets. The combination was identified here. It needs a distinct test to support an out-of-sample claim. [All eight results](SUPPORT_SPLIT_RESULTS.json) · [Arithmetic](receiver_checks/factor.py) · [Exhaustive seven-token fixture](receiver_checks/test_factor.py)

## Independent follow-up

The rule chosen here subsequently passed the [frozen comparison on SRON](SPLIT_CONFIRM.md). The [two-margin theorem](HYBRID_SHIFT.md) explains exactly which terms must transfer and where a change of source can break the result.
