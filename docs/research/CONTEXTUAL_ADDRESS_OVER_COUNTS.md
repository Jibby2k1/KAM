# Can learned context improve a count-based address?

A variable-order cache beats the preceding frozen KAM receiver. This pilot asks a narrower architectural question. Can a learned contextual head improve predictions by redistributing the cache's own position weights? The fitted dot and SiLU heads reduce training loss. Neither improves all-byte likelihood over the frozen count reference on archived development.

![Fit and development traces show a gap between improving the fitting objective and improving held predictions.](../demo/contextual-address-over-counts.png)

## Hold the local prediction and total copy mass fixed

An order-four count model can be written as a local contribution plus weighted older positions. The weights of positions that emit the same token add together. This decomposition reproduces the fitted count probabilities before any learning, including the backoff to shorter suffixes and the frozen local gate.

The new heads can only tilt the resulting older-position weights. A lexical control uses suffix depth, age, and token frequency. Matched dot and SiLU arms also project the frozen query and key states to eight shared score coordinates. The two contextual arms have the same parameter counts, exposures, initialization at the count prediction, and 64-update AdamW schedule. Learning uses the sum of the probabilities of all older occurrences that emit the target. It does not need any individual occurrence to be marked correct.

For a copyable token, the gradient for each position is its unconditional address probability minus its probability conditional on producing the observed token, weighted by the copy branch's posterior responsibility. If no older position emits a token, changing address weights keeps that token's probability fixed through the local term. [Five Lean identities](AddressMarginal.lean)

## Results on archived development

| Comparison | Paired gain in millibits per byte |
| --- | ---: |
| Learned lexical residual vs. fixed count cache | +0.35 [0.18, 0.52] |
| Contextual dot vs. fixed count cache | −3.84 [−6.93, −1.52] |
| Contextual SiLU vs. fixed count cache | −1.07 [−3.68, 0.85] |
| Contextual SiLU vs. matched dot | +2.77 [1.60, 4.00] |
| Contextual dot vs. learned lexical residual | −4.19 [−7.28, −1.85] |
| Contextual SiLU vs. learned lexical residual | −1.42 [−4.01, 0.48] |

Positive scores mean lower negative log likelihood. Intervals resample 128 whole development hosts, with effects first averaged over three paired checkpoint seeds. The validation rule requires at least 2 millibits/byte over both the count cache and lexical residual, all seeds positive and both paired intervals above zero. Neither arm qualifies. SiLU is better than the matched dot arm under this schedule and does not improve over the count cache. In the fixed-branch design, the no-copy cohort is 37.8% of token positions and retains its probability to numerical precision.

## Causal and geometric checks

A cross-token rotation permutes only contextual scores among older positions with identical capped suffix depth and frequency. It keeps the count, eligibility and lexical score at each recipient. Native dot scores improve by +1.88 [0.53, 3.24] millibits/byte over this rotation. The same-token rotation moves the score by less than 0.01 millibits/byte. The contextual direction carries some useful information relative to permuted directions, while its overall tilt still loses to counts. For SiLU the corresponding cross-token effect is +1.09 [−0.01, 2.22]. The equal-count tie group with a matching target covers only 1.9% of positions. Both contextual arms lose in this small group. The result limits evidence for resolving natural lexical ties under the tested representation, exposure and loss.

During fitting, the dot head improves by 13.78 and SiLU by 6.78 millibits/byte. The participation rank of the linear projection product grows to 3.70 for dot and 2.69 for SiLU at the final step, averaged across seeds. This statistic describes the fitted linear maps. The nonlinear score geometry is input dependent. Restricting either contextual head to its best 12 positions further worsens log likelihood by about 6.6 millibits/byte versus using all eligible positions.

The frozen-count comparison is retrospective. The later December 10 seal remains unopened. There is no pretraining claim from this comparison.

## When the predictive gain disappears

A separate replay of the saved checkpoints measures development without selecting a different stopping point. Dot reaches +1.36 [−0.06, 2.61] millibits/byte over counts after 16 updates. SiLU reaches +1.12 [0.18, 2.04] after 32. Both are below the 2 millibit/byte practical threshold. At those best measured checkpoints the comparison with the learned lexical residual still has an interval including zero. By update 64, both score below the count baseline even though their fitting losses continue to fall. This is evidence of a fit-to-development gap under the tested schedule.

HPG training 55213856 and development replay 55213941 completed all six RTX 6000 tasks with zero Bala reservations. Two superseded training launches identified numerical reconstruction and dtype issues before usable results. The corrected run retains the same candidate models and decision rule. The count reference replays within 4.1e−6 nats per development host. [Paired decisions and fit traces](CONTEXTUAL_ADDRESS_RESULTS.json) · [Development checkpoint replay](CONTEXTUAL_ADDRESS_CURVES.json)
