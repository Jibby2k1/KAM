# What kept changing after the early live-token checkpoint?

The learned value maps continued to move between updates 64 and 256 in all four matched adapter arms. The average endpoint displacement was **71.9–73.3% of the step-64 norm**, depending on the arm. Held-out PG-19 loss was higher at 256 in every arm, and strict HotpotQA retrieval was lower in three. The magnitude of continuing parameter motion therefore gives a different picture from the held scores. [Original matched training and benchmark comparison](LIVE_TOKEN_FACTORIAL.md)

## The four checkpoint ages

![Matched learning curves for value-map movement, nonlinear query energy, PG-19 loss and strict HotpotQA retrieval](../demo/media/live-token-operator-trajectory.png)

Each point averages three paired fits with the same data and order, frozen Llama 3 8B backbone, trainable parameter count and training work. For value movement we average across each fit's four heads in four adapter layers. We compose the head's value input and output maps through the adapter's shared down and up projections in double precision. The horizontal axis spans 262,144 to 1,048,576 training target tokens per fit. All 48 preserved weights matched both the original training and held-evaluation archive commitments. [Methods and study scope](../../scripts/replay_inputs/live_token_operator_trajectory/PROTOCOL.md) · [Aggregate receipt](../../scripts/replay_inputs/live_token_operator_trajectory/trajectory.safe.json)

| Adapter | Value-map movement at 256 | PG-19 NLL at 64 → 256 | HotpotQA strict accuracy at 64 → 256 |
| --- | ---: | ---: | ---: |
| Soft linear | 73.28% | 2.61123 → 2.61464 | 69.62% → 66.84% |
| Soft SiLU | 73.27% | 2.61125 → 2.61468 | 69.79% → 67.71% |
| Top-four linear | 71.88% | 2.60965 → 2.61203 | 68.92% → 67.71% |
| Top-four SiLU | 72.08% | 2.60942 → 2.61205 | 67.71% → 68.06% |

At steps 128 and 192 the value-map displacement was already 56.6–57.1% and 68.8–69.8%, respectively. The distance from the earliest checkpoint rose throughout the sampled window in all four arm averages. Four sampled ages and a scheduled learning-rate decay give limited evidence about a longer-run limit. PG-19 covers 24 frozen books. HotpotQA requires the correct endpoint in both answer orders on 192 questions.

The same saved margins separate the average preference for the annotated answer from its sensitivity to A/B presentation. The adapters’ **24.13–25.35-point** strict gain over untouched Llama at update 256 comes with only a **0.35–0.69-point** change when both logit differences are aligned and averaged before deciding. The mean margin and the order half-gap both continued to fall after update 64. [Exact margin decomposition and checkpoint figure](LIVE_TOKEN_MIRROR_TRAJECTORY.md)

## How much nonlinear query structure appeared?

For this bias-free query branch, negating the input exposes an exact decomposition. Half the difference of the two responses is a linear map. Half the sum captures the even component that SiLU can introduce. If the scalar entering SiLU is $a$, these are $a/2$ and $a\tanh(a/2)/2$ before the learned output projection. In a fixed, isotropic probe of the adapter coordinates, the even component contributed **6.3–7.0%** of the branch's squared output across the SiLU arm averages and four checkpoint ages. Its RMS size roughly doubled from 64 to 256 as the branch grew, while its fraction remained in that range.

This probe measures the learned query branch, before it is added to the stock query and scored against keys. Its radius uses the typical step-64 down-map norm and it uses synthetic directions. It leaves the size and importance of the nonlinear contribution on real inputs open. The similar value-map trajectories and small held differences between SiLU and linear show why the next intervention should remove the even component while preserving the same trained odd map, keys, values and prompt. Equal-dose sham edits and a fresh family split can then test whether curvature changes which evidence is used. [Original fixed-seed contrasts and intervals](LIVE_TOKEN_FACTORIAL.md#results-at-the-matched-final-checkpoint)

That intervention has now been run at layer 23 on the archived prompts. Removal's answer-margin effect differed by age, while its strict retrieval effect stayed within one percentage point at both ages. The nominal amplification matched the removal's realized size and had weaker directional alignment, especially at update 64. [Native SiLU intervention](LIVE_TOKEN_EVEN_INTERVENTION.md)

An identical-window replay shows that both top-four variants continued to fit their training text. Verification cross-entropy fell **0.04754–0.05354 nats per token** from 64 to 256 across all six seed–arm trajectories, while the earlier held PG-19 loss rose. The equal-fit match selects update 128 for both variants in every seed. Its three verification intervals fit inside the registered ±0.010 window. The observation separates declining fit loss from held behavior at these saved ages. [Fixed training windows and domain-level results](../../scripts/replay_inputs/live_token_fit_loss/RESULT.md)

HPG CPU job **54048556** verifies all 48 checkpoints and completes in 17 seconds. The runner's generated tests compare the factored and dense operator norms and the analytic odd/even components against the actual SiLU implementation. No GPU reservations were needed for this replay. [CPU analysis](../../scripts/replay_inputs/live_token_operator_trajectory/trajectory.py) · [Vector figure](../demo/media/live-token-operator-trajectory.pdf)

## Does later shape motion leave the early plane?

A separate checkpoint-only replay normalizes the whole value map and asks whether the update-192 to update-256 movement lies in the plane of the first two measured maps. About **96.5%** of squared movement is outside that plane in both top-four arms. The registered SiLU-minus-linear difference in outside-plane length is **+0.00000394**, well below the +0.05 target. [Paired result and projection figure](../../scripts/replay_inputs/live_operator_shape/RESULT.md)


## Native score geometry across all adapter heads

A replay of the 2Wiki score archives measures how the four adapter layers rank annotated evidence against matched background. On 148 unlinked families, all four heads at layer 23 improve by similar amounts in the two arms, averaging **+2.06 points** for linear and **+2.02** for SiLU. The full 16-coordinate rank profiles connect at shorter distances after training in both arms. [Native geometry, paired site maps and Lean checks](../../scripts/replay_inputs/live_token_native_head_geometry/RESULT.md)
