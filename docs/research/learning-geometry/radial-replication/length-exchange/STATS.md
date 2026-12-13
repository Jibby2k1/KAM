# Fixed update-128 analysis

Evaluate each arm once at update 128 on the original 1,024 opened RFC reports with 150 targets per report. Calibrate by the unchanged development-only rule. Primary metrics are calibrated NLL in nats per target and natural log rank. Report top-one accuracy as a separate outcome and include perplexity, mean reciprocal rank and raw losses descriptively.

Let O, B, L and D denote losses of ordinary, both, length and direction. Use negative accuracy in place of loss with integer correct-token counts until normalization. Compute all nine effects per scorer and metric.

| Effect | Definition |
|---|---|
| Native saving | O−B |
| Length at unchanged history | O−L |
| Length at rescaled history | D−B |
| History at ordinary length | O−D |
| History at rescaled length | L−B |
| Length minus history | D−L |
| Length main effect | (O−L+D−B)/2 |
| History main effect | (O−D+L−B)/2 |
| Interaction | O−L−D+B |

The two main effects sum to the native saving. Positive interaction means the length benefit is greater with unchanged history. This can indicate overlapping effects. Negative interaction means a larger length benefit with rescaled history.

Use 50,000 paired Cartesian bootstrap draws, PCG64(55887). Draw all rows of six start indices first, four order indices second and 1,024 report indices last, with replacement and row-major int64. Form the full Cartesian product including multiplicities using common draws across all conditions. Use linear percentile bounds at .025/54 and 1−.025/54 for 9 effects × 2 scorers × 3 metrics. Equal weight for each start, order and report. Intervals are approximate given few starts, few orders, tail resolution and possible dependence between RFC subjects.

A positive joint effect requires both adjusted lower bounds strictly above zero, at least .001 nat mean saving, and positive marginal means on both metrics for all four orders and at least five common starts. Reverse signs using upper endpoints for negative effects. Otherwise unresolved. Assess accuracy separately with the same interval and consistency criteria and no magnitude floor. A common sign requires agreement between scorers.

Interpretation requires a positive native joint result on both scorers. Test consistency of a mechanism by requiring a positive main effect and both simple effects positive under the same joint rules. Both mechanisms may qualify. Claim a larger contribution only for a consistent mechanism when D−L also resolves directly in its favor. Discuss any resolved interaction through its simple effects. Failure to resolve an effect cannot show sufficiency, absence or equivalence. This study conditions on the opened reports and the chosen early endpoint. It cannot establish new-source transfer or final model quality.
