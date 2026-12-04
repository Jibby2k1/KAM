# How often did SiLU curvature change the selected tokens?

Removing the nonlinear part of the query changed **52 of 4,608** final-query shortlists at update 64 and **79 of 4,608** at update 256. Each change replaced one key out of four. The change rate grew in all three fits, and the pooled late rate was **1.71%**. Earlier answer scoring on the same panel found a **−0.52-point** late change in strict retrieval, with a paired interval reaching zero. [Frozen protocol](../../scripts/replay_inputs/live_token_even_route/PROTOCOL.md) · [Aggregate shortlist receipt](../../scripts/replay_inputs/live_token_even_route/even-route-pooled.safe.json) · [Answer-level intervention](LIVE_TOKEN_EVEN_INTERVENTION.md)

![Shortlist changes by head and distractor cohort at the two training ages](../demo/media/live-token-even-route.png)

[Vector figure](../demo/media/live-token-even-route.pdf)

| Update and edit | Changed head presentations | Linked / unlinked | Union-weighted Jaccard | Centered score change RMS |
| --- | ---: | ---: | ---: | ---: |
| 64, remove | 52/4,608 (1.13%) | 27/2,304 · 25/2,304 | 0.9944 | 0.000981 |
| 64, amplify | 56/4,608 (1.22%) | 22/2,304 · 34/2,304 | 0.9939 | 0.001030 |
| 256, remove | 79/4,608 (1.71%) | 39/2,304 · 40/2,304 | 0.9915 | 0.003618 |
| 256, amplify | 95/4,608 (2.06%) | 46/2,304 · 49/2,304 | 0.9897 | 0.003771 |

The mean stock fourth-versus-fifth gap grew from **0.02831 to 0.04223**. The centered score displacement from removing curvature grew **3.69-fold**. Its edit can alter a ranking only through score differences, so the displacement measure subtracts the average change across legal keys in each row. A conservative gap test certifies preservation in 86.61% of removal rows at update 64 and 63.13% at update 256. The observed native selection was unchanged in 98.87% and 98.29%, respectively. The strict certificate is sufficient and leaves some unchanged rows uncertified. There were zero stock fourth-versus-fifth ties at either age. [Exact score observer](../../scripts/replay_inputs/live_token_even_route/route_observation.py)

After BF16 projection, the amplification direction aligns better with the removed even component in centered score space than in query coordinates. At update 256 the final-query cosine spans **0.47–0.86** across fits. The corresponding score cosine spans **0.83–0.97**. These values are specific to the final query. The earlier study pools displacement over all query positions and reports a different angle. [Whole-query edit geometry](LIVE_TOKEN_EVEN_INTERVENTION.md#the-size-and-direction-of-the-perturbation-tell-different-stories)

## What the measurement identifies

The observer intercepts the existing FP32 top-four operator after the native BF16 query and key projection. The source keys, values, legally scoreable positions, and previously recorded stock and edited answer margins reproduce exactly. The diagnostic counts four heads, two presentations, and three fixed fits on the same 192 questions at each age. Head presentations within a question are dependent. These are descriptive percentages on the reused panel. The edit acts on all queries at adapter layer 23. The observer sees only the final query, where unchanged membership can still change weights. Neither membership counts nor the score norm say which selected key holds answer evidence.

The HPG seeds completed on non-Bala RTX PRO 6000 GPUs. Slurm array indices were `54060740_0`, `54060741_1`, and `54060741_2`. The receipts carry the Slurm task job identifiers `54060740`, `54062167`, and `54060741`. Replay them through the standard-library [reducer](../../scripts/replay_inputs/live_token_even_route/reduce_routes.py). The exact report retains aggregate source hashes and no per-question outputs.
