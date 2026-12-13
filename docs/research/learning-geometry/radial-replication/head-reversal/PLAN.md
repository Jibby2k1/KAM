# Is sensitivity symmetric when we reverse the exchange?

This exploratory follow-up uses the same opened reports after the original matched gap reversed for dot and was unresolved for radial. Split the cost into a part that changes sign and a part that stays fixed when the matched displacement is reversed. This determines whether the apparent sign conceals opposing contributions.

## Frozen fits and edits

Use the original plain recent-prior width-192 models at step 2,048, starts 50111–50116 and four orders with dot and radial scoring. Keep the original development temperatures and frozen head choices. For each model and layer the two selected heads are first and last under ascending stable sort by recent mass across the original eight development windows and all 150 queries. Never reselect heads on PNNL. Exchange both directions within the same 512 adjacent report pairs (i with i XOR 1). Each report contributes 150 targets.

Intervene in one layer at a time. All later operations run normally. For a remote exchange, hold the recipient attention weights fixed and replace only values at keys j ≤ t−3 with the partner's at the same index in the selected head. The raw intervention and baseline are those of the prior study.

Let z be the recipient attention output **after** the output projection, immediately before residual addition. For each query compute d_L and d_M as the differences of projected outputs under the raw least-local or most-local exchange versus z. Subtract in float64. Set r = min(‖d_L‖₂, ‖d_M‖₂). The matched vector for head h is d_h times r/‖d_h‖₂ for positive norm and zero otherwise. If either edit vanishes, both matched edits vanish. This controls the size of the input to the downstream residual computation. It leaves individual head computations, directions and later nonlinear responses free to differ.

For the reverse intervention, subtract the matched displacement from the original projection. This preserves its line, norm and head subspace in exact arithmetic. It need not produce a natural activation. Cast both matched and reversed states to model precision before residual addition. Replay all eight unchanged arms and geometry against the previous head matching study before analysis.

Suppress remote keys separately in each of the two selected heads by renormalizing softmax over visible recent keys (current and up to two previous positions). Also suppress all three heads together as in the original study. The middle head enters the joint intervention only. Joint effects need not sum across heads. Suppression measures benefit relative to redistributing weight onto recent values. Foreign report exchanges can create distribution shift. A cost of exchanging values does not establish net predictive benefit.

Require verified original fits, unchanged head selections and frozen calibrations. Check own, both original remote exchanges and original all-head suppression per report against the earlier receipts within 1e−10 absolute tolerance. Independently compare all four control means per fit and layer against archived cells. Stop if any checks fail.

## Tests

For each scorer and layer measure costs in calibrated NLL per target and mean natural log rank as edited minus own. Positive costs mean the unedited model predicted better. Register nine costs and six additional effects.

* Raw, matched, reversed and suppressed in each extreme head, plus joint suppression.
* For each extreme head the odd cost is half of matched minus reversed cost. The even cost is their average. Each gap subtracts the most-local contribution from the least-local contribution. Positive odd means the forward swap hurt more than its reflection. Positive even means the average of both perturbations hurt. These are finite differences, with no assumption of linearity or quadratic response.
* The primary effects are the odd and even gaps in layer two. Compare layer two minus layer one for each gap and for each least-local component. Require both scorers in the same direction for any shared result. No predictor promotion or transfer test.

Average both exchange directions per pair before resampling, including suppression and baseline. Draw 50,000 paired Cartesian bootstrap replicates with replacement via PCG64(51479). Draw int64 indices for all starts, then orders, then pairs in row-major order. Include every combination with multiplicity. Apply the same draws to all arms. Use linear percentile limits at 0.025/136 and 1−0.025/136 jointly across 120 layer-specific and 16 cross-layer tests. Intervals condition on this panel, head selection, fixed pairings and fixed reversal.

Require adjusted lower bounds strictly positive for both metrics, mean NLL effect ≥0.001 nats per target, positive means on both metrics in every order and at least five common starts. Reverse for negative effects. Otherwise unresolved.
