# Do distant values help a model with a recency prior?

The attention maps in xpiecepriorrange-v1 motivate a mechanistic test on the same opened PNNL reports. Exchange values between reports while holding the receiving head's attention weights fixed. A performance drop measures dependence on the intervention. A second test asks whether the intact model predicts better than a version restricted to recent keys. These answer different questions. A model can suffer under foreign values yet improve when distant keys are removed altogether.

## Fixed design

Reuse plain width-192 dot and radial models with the recent prior at step 2,048. Use the six original starts 50111–50116 crossed with four orders. Use each model's original development temperature throughout. The 1,024 reports each contribute 150 prediction targets. Form 512 fixed adjacent pairs in the original order, pairing index i with i XOR 1 in both directions. No matching by loss or outcomes. These are different windows, potentially related by source or subject. Pairing handles dependence introduced by exchange but cannot guarantee independent topics.

For each fit and layer rank three physical heads by mean recent softmax mass on the first eight fixed development windows across all 150 queries at step 2,048. Use ascending stable sort by mass, retaining the first (least local) and last (most local) indices. These assignments stay fixed on every report and in every bootstrap. Recent keys include the current position and up to two predecessors. Distant keys end three positions before the query. Average over all queries including those without any distant keys.

Compare six conditions at each layer.

* Own unmodified predictions.
* Remote exchange in the least-local head, then separately in the most-local head.
* Recent exchange in those same heads separately, using the identical donor pairs.
* Suppression of all remote keys in all three heads of that layer with softmax renormalized over recent keys.

For each exchange, add the selected attention weights times donor minus own values to the head output before concatenation. Replace same-index values using only visible keys in that region. Use one intervention in one layer per pass. Recompute all subsequent operations, including second-layer attention following first-layer changes. This compares total downstream sensitivity at two distinct sites. The donor can induce distribution shift, including mismatched context and different value magnitudes. A recent value in layer two may already contain distant information. Suppression also changes recent weights and leaves other paths intact.

Require archived trace, training row, epoch, development and ranking-mass checks, own-source shams for both remote interventions and exact restoration after each edit. Reproduce archived own scores on every report and independently by fit within 1e−10 absolute tolerance. Stop on any failure. No held report or label guides head selection.

## Estimates

Measure calibrated NLL in nats per target and natural log rank. Define costs as edited minus own. Positive means the intact prediction was better. For each layer and scorer test eight effects for each metric.

| Label | Cost or difference of costs |
|---|---|
| remote-least | remote exchange in the least-local head |
| remote-most | remote exchange in the most-local head |
| recent-least | recent exchange in the least-local head |
| recent-most | recent exchange in the most-local head |
| suppress | all-head suppression of remote keys |
| head-gap | remote-least minus remote-most |
| region-gap | remote-least minus recent-least |
| specificity | head-gap minus (recent-least minus recent-most) |

Test layer two minus layer one directly for remote-least, head-gap, region-gap and suppress in each scorer and metric. No inference comparing widths or dot against radial. For descriptive context report the physical indices, development and held recent masses, held remote complements, and exchange costs divided by the corresponding mean mass across all evaluated queries of that fit and selected head. Omit the ratio when that mass is below 0.01. Report the coverage of each ratio. Mass cannot account for value magnitude, directions, cancellation or nonlinear responses. No decisions use ratios.

## Paired uncertainty and decisions

Average both directions of each exchanged pair **before** resampling, including controls. Use 50,000 common paired bootstrap draws over the Cartesian product of starts, orders and pairs. Draw int64 indices with replacement using PCG64(50977), all starts first, then all orders, then all pairs in row-major order. Keep multiplicities and apply each draw across every intervention, layer and scorer. Use two-sided linear percentile limits at 0.025/80 and 1−0.025/80, jointly adjusting all 64 layer-specific and 16 interaction tests. The intervals condition on this source, fixed pairing and selection panel.

Positive requires strictly positive adjusted lower bounds on both metrics, mean NLL cost of at least 0.001, positive means on both metrics in all four orders and at least five common starts. Reverse for negative with upper bounds. Otherwise unresolved. Use the same rule for interactions. Report all signs including improvements from an edit.

* Primary dependence requires positive remote-least. Report remote-most separately. A negative result indicates improvement under the specified replacement. An unresolved contrast cannot establish independence.
* Net predictive benefit relative to suppression requires positive suppress. Negative suppress favors restricting that layer to recent keys. No individual head benefit follows from this all-head test.
* Preferential remote dependence of the least-local head requires primary dependence plus positive head-gap and specificity. Claim stronger sensitivity to remote than recent exchange within that head only with positive region-gap as well.
* Require a positive layer interaction and positive second-layer effect for any claim of stronger positive second-layer cost. Require both scorers for shared conclusions. No generalization claim without a fresh source.
