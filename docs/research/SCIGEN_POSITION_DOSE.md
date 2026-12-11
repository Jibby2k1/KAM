# Does the current token choose a better fact-edit dose?

Compare two parameter-matched linear predictors. One reads the block-16 state before the first description token. The other reads that layer at the current prediction position. Each sees only the original prefix and predicts the sign of the response to a fixed SQUALL direction or its signed-permutation control. Both estimate the same slope from training evaluations at doses −4 and +4. At evaluation, take one signed step at one position and measure the actual loss. Use 192 fitting papers and 48 opened development papers from separate SciGen roles. Each paper supplies one linked and one ordinary position. All three frozen endpoints score the same positions. The earlier expert set remains outside this comparison.

![The current-state policy agrees with the better sign more often on Flash in the point estimate, but its net next-token loss reduction remains below zero.](../demo/scigen-position-dose.png)

| Linked NLL reduction, nats/token | Protected | Flash |
| --- | ---: | ---: |
| Current state, SQUALL axis vs zero dose | −0.043 [−0.119, 0.024] | −0.040 [−0.118, 0.030] |
| Current state over prefix state, same axis | −0.012 [−0.074, 0.047] | −0.005 [−0.070, 0.057] |
| SQUALL over shuffled axis, both current state | 0.001 [−0.081, 0.078] | −0.003 [−0.088, 0.076] |

Both modes miss the required +0.025 nats/token gain over each matched control. On Flash, current-state sign agreement is 56% versus 45% for the prefix feature. Those are point estimates. The local slope predictor also has higher squared error than predicting zero on linked positions in both modes. [Locked scores and paired intervals](SCIGEN_POSITION_DOSE_RESULTS.json)

The diagnostic divides positions by whether either signed dose actually lowers loss. On about 28–29% of linked positions, both signs are as bad as or worse than zero. Those positions contribute −0.024 nats/token protected and −0.017 Flash to the mean loss reduction from the local policy. On the remaining positions, contributions still have negative point estimates, −0.020 and −0.023, with intervals spanning zero. An oracle abstention rule therefore removes one verified source of loss and leaves unresolved whether this predictor can choose useful signed edits. These outcome-based groups explain performance after scoring. They are unavailable as inputs to the receiver. [Decomposition with paired intervals](SCIGEN_POSITION_DOSE_DECOMPOSITION.json) · [Exact three-dose decision in Lean](AMPLITUDE_SURROGATE.md#when-the-correct-sign-still-calls-for-zero-dose)
