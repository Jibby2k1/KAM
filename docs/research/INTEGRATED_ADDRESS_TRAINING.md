# What happens when the memory read is trained in the prediction loss?

Prior auxiliary address supervision improved conditional choices and slightly worsened ordinary language modeling. This experiment puts the count-and-context read inside the actual next-token likelihood. The resulting contextual reads improve likelihood slightly on their own trained decoders. Neither complete system meets the advancement criterion against fixed counts and the shuffled-context control.

![Matched continuation curves and paired effects. Turning the read on at a fixed trained backbone makes a tiny positive difference. The complete models do not clear the comparison gate.](../demo/integrated-address-training.png)

## A matched start and a fixed lexical reference

Each seed starts at the same recent-window checkpoint and optimizer state. Five arms compute the same prediction branches for every scored token, and backpropagate ordinary next-token loss for the selected prediction. The selected branch is local-only, fixed count, dot residual, SiLU residual, or shuffled-context residual. In the three contextual arms, one trainable scalar starts at zero. The decoder weights can update throughout. All arms see 1,024 updates and 2,097,152 target bytes in identical order within a seed.

The lexical count component is written as a local contribution plus probability distributed over older positions. The contextual correction tilts probabilities only within groups of positions sharing exact lexical evidence. It cannot move probability between groups. The archived mixture's gate coefficients are kept fixed, with no gate gradient. The gate's inputs reflect the current decoder and exact counts. The shuffled arm rotates contextual scores among the same candidate tokens within a lexical class. This retains lexical mass, exposure and computation while breaking the learned score's assignment to a token. [Lean bounds and log-score decomposition](IntegratedRead.lean)

## Paired development results

Positive values mean lower negative log likelihood. The scores below are millibits per byte on 128 archived development hosts and 32,768 target bytes, with 95% intervals resampling hosts and averaging three paired seeds.

| Contextual arm | Gain over fixed count | Gain over shuffled context | Direct gain over its own decoder with counts only |
| --- | ---: | ---: | ---: |
| Dot | +0.326 [−0.048, 0.687] | −0.558 [−0.954, −0.161] | +0.009 [0.002, 0.016] |
| SiLU | −0.343 [−0.749, 0.039] | −1.227 [−1.653, −0.804] | +0.066 [0.018, 0.113] |
| Shuffled context | +0.885 [0.465, 1.315] | Reference | +0.000 [−0.006, 0.007] |

Fixed-count token perplexity is **22.249**, compared with **27.398** for local-only training. The contextual counterparts are **22.238** for dot, **22.260** for SiLU, and **22.220** for shuffled context. The nonlinear contextual arm obtains a larger direct read effect in this pilot, while its complete predictor scores worse than dot by 0.669 [0.362, 0.975] millibits/byte.

The direct read changes only the 11.57% of targets present in an eligible tied class. For the dot arm, 0.317 of the total 0.326 gain over fixed count comes from the count prediction of its updated decoder. For SiLU, that decoder-level term is −0.409 and the direct read recovers 0.066. For the shuffled arm, about 0.885 of its 0.885 gain comes from the decoder-level term. The fixed-decoder contrast shows some useful assignment of contextual scores. The full-arm contrast limits the case for an architectural improvement in ordinary language modeling.

The advancement requirement was 2 millibits/byte versus both fixed count and shuffled context, with positive paired intervals and seed effects. Neither model passes. Neither the independent encyclopedia nor later Federal tape has been scored by these models.

All fifteen paired cells in HPG array 55218527 and smoke job 55218526 completed on RTX 6000 GPUs with zero Bala reservations. Endpoint choice and evaluation criteria were pinned before the runs. [Paired results, exposure, and trajectories](INTEGRATED_ADDRESS_RESULTS.json) · [Independent conflict panel dependence](ENCYCLOPEDIA_CONFLICT_DEPENDENCE.md)

## The bounded read still has room to improve

A separate label-aware calculation on the final fixed-count decoder assigns the largest permitted probability to the correct continuation inside each eligible tie class. With the same class masses and logit bound as the learned read, the ceiling is **10.34 millibits/byte** on the archived development panel. The learned direct effects are smaller than 0.07 millibits/byte. The ceiling measures room to improve when the target is known. It does not identify how much of that room a deployable predictor can learn. All three oracle replay jobs completed on RTX 6000 in array 55218717. [Exact-scope ceiling](INTEGRATED_ADDRESS_ORACLE.json)
