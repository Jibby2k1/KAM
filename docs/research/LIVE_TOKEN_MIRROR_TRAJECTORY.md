# The live-token adapters became less sensitive to answer order

On the 192 frozen HotpotQA questions, untouched Llama answered **42.71%** correctly in both option orders. The four adapted readers reached **66.84–68.06%** at update 256. If we instead average the two logit differences after aligning candidate order, untouched Llama reaches **89.58%** and the adapted readers reach **89.93–90.28%**. The latter changes are **+0.35 to +0.69 points**, with every paired interval crossing zero. The improvement in passing both presentations comes with smaller differences between presentations. [Original matched factorial](LIVE_TOKEN_FACTORIAL.md) · [Replay and all contrasts](../../scripts/replay_inputs/live_token_mirror_trajectory)

![Average correct-answer margin and answer-order sensitivity across four saved ages, with the final strict-accuracy change split into two arithmetic terms](../demo/media/live-token-mirror-trajectory.png)

[Vector figure](../demo/media/live-token-mirror-trajectory.pdf)

## Two numbers describe a mirrored pair

Let $m_1$ and $m_2$ be the correct-minus-incorrect logit margins in the two presentations. Their mean $c=(m_1+m_2)/2$ measures the average preference for the correct endpoint. Their half-gap $g=|m_1-m_2|/2$ measures how much that preference moves when the choices are exchanged. The weaker margin is exactly $c-g$, and strict success means $c>g$. For example, margins of $+3$ and $-1$ give a positive mean of $1$ but a half-gap of $2$, so one order fails. The mean-based decision can be made without labels by aligning the two outputs by candidate identity. Labels enter only when scoring its accuracy. [Lean proofs of the threshold and decomposition](../../scripts/replay_inputs/live_token_mirror_trajectory/MirrorThreshold.lean)

| At update 256 | Strict accuracy | Mean-based accuracy | Mean margin (logits) | Mean half-gap (logits) |
| --- | ---: | ---: | ---: | ---: |
| Untouched Llama | 42.71% | 89.58% | 2.225 | 2.716 |
| Soft linear | 66.84% | 89.93% | 1.875 | 1.279 |
| Soft SiLU | 67.71% | 90.10% | 1.875 | 1.291 |
| Top-four linear | 67.71% | 90.10% | 1.768 | 1.217 |
| Top-four SiLU | 68.06% | 90.28% | 1.776 | 1.212 |

The mean half-gap fell by **1.43–1.50 logits** versus untouched while the mean margin fell by **0.35–0.46 logits**. To account for each strict accuracy change, replace one of the two quantities at a time in the threshold $c>g$ and average the two replacement orders. The half-gap term is **+29.34 to +31.34 points** across the four arms. The mean-margin term is **−6.08 to −4.60 points**. These two terms sum exactly to the observed strict gain. For any individual question where both quantities decrease, the mean-margin term is nonpositive and the order term is nonnegative. They are an arithmetic decomposition of the recorded outputs. The mixed terms can combine scores from different checkpoints, so they do not establish an internal causal pathway.

The same pattern holds within both 96-question cohorts. For top-four SiLU, the strict increase over untouched is **+25.00 [16.67, 33.33] points** for linked foils and **+25.69 [17.36, 34.38]** for unlinked foils. The order term is **+32.12 / +30.56 points** and the mean-margin term is **−7.12 / −4.86 points**, respectively. [Full linked and unlinked results](../../scripts/replay_inputs/live_token_mirror_trajectory/aggregate.safe.json)

## What changed after update 64

All arms continued to reduce the half-gap, by **0.109–0.181 logits** from the first to the last saved checkpoint. Over the same interval, their mean margin fell by **0.259–0.288 logits**. At the top-four SiLU endpoint, the order term contributes **+5.82 [3.73, 8.16] points** and the mean-margin term **−5.47 [−7.55, −3.54] points**, leaving **+0.35 [−1.91, 2.60]** strict points. The apparent plateau in strict accuracy contains two moving quantities.

Comparing the two top-four fits directly, SiLU minus linear is **−1.22 [−2.26, −0.17] strict points** at update 64 and **+0.35 [−0.52, 1.39]** at 256. Its answer-order half-gap difference moves from **+0.0080 [0.0009, 0.0151]** to **−0.0056 [−0.0123, 0.0009] logits**. For soft selection, the half-gap comparison moves in the opposite direction, from **−0.0163 [−0.0229, −0.0094]** at 64 to **+0.0120 [0.0060, 0.0183]** at 256. These retrospective age-specific comparisons offer no consistent pattern of an order-sensitivity benefit from SiLU across selection policies. The earlier single-layer curvature removal is the separate causal check on these reused questions. [Native curvature intervention](LIVE_TOKEN_EVEN_INTERVENTION.md)

The replay authenticates all 48 archived adapter checkpoint IDs and rechecks both original predictions for all 9,408 question-by-checkpoint pairs including untouched. Intervals are pointwise 95% over 8,192 whole-question draws shared by the compared fits. The three fitted seeds and the checkpoint schedule are fixed. This follow-up reuses the same frozen held questions and makes no new model forwards. A fresh evidence intervention should vary the evidence while holding the option order fixed, repeat it in the other order, and carry the two-order average of untouched Llama as a baseline for correct evidence preference.
