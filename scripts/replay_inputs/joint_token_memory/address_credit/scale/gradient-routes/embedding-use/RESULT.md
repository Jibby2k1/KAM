# Do the input and output embedding effects transfer on their own?

The [gradient-route intervention](../RESULT.md) found a native improvement when the auxiliary loss can train the key embeddings. Those embeddings are tied between the input sequence and output classifier. This test studies their two trained uses after fitting. It crosses the head-only and key-only checkpoints, the two arms with the shared query route detached.

We exchange the input table, contextual blocks plus final normalization, and output table independently. Memory is bypassed for every forward pass, and no hybrid is trained. Three paired seeds score the identical **196,608 native validation targets** and the previous book and regulatory panels. Both intact endpoints reproduce their earlier bypassed losses. The letters H and K below identify the head-only and key-only fit.

| Input table | Blocks | Output table | Native NLL |
| --- | --- | --- | ---: |
| H | H | H | 6.42524 |
| H | H | K | 9.98661 |
| H | K | H | 12.63607 |
| H | K | K | 7.71108 |
| K | H | H | 7.48415 |
| K | H | K | 10.32660 |
| K | K | H | 11.70692 |
| K | K | K | 6.38117 |

The intact key-only model improves by **0.04407 [0.00784, 0.06535]** nats/token over head-only, with a joint host-and-seed interval. All six mixed checkpoints have higher NLL than either intact checkpoint. Even keeping the input and output tables tied to the same donor leaves a penalty if the contextual blocks come from the other fit. This is evidence of learned compatibility across the three components.

An exact average over the six insertion orders assigns **+0.18853**, **−1.07967**, and **+0.93522** nats/token to input, blocks, and output changes in the native grid. These values sum to the intact improvement. Each term also reflects the behavior of the mixed configurations, and all three joint intervals include zero. The large cancellation prevents treating these terms as portable component benefits or as shares of the training gradient.

At one-quarter dose, moving only one use of the embedding table toward the other fit worsens native NLL in both directions. The real directions perform differently from the signed-coordinate shams, which preserve the norm of each token row's change. Neither use clears the registered criterion in both recipient directions. The result motivates testing whether paired hidden-state alignment can rescue part of the swap penalty. It leaves the cause of the trained compatibility open.

All three HPG jobs in 54422290 completed. [Fixed procedure](PROTOCOL.md) · [Aggregate grid and paired estimates](summary.json) · [Figure script](plot.py)

The [paired alignment follow-up](../alignment/RESULT.md) removes roughly 95% of the native output-swap penalty, with a remaining gap in both directions.
