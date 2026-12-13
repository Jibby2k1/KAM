# Does direction explain the larger cost of exchanging distant values?

This exploratory follow-up reuses the opened PNNL panel from xpiecedistant-v1. The primary question concerns layer two. Does the least-local versus most-local difference persist with the same projected displacement length per query? Does that difference exceed the one obtained after scrambling both directions? The controls distinguish sensitivity to length from sensitivity to a particular orientation. They cannot isolate semantics from downstream readout or establish transfer.

## Frozen fits and edits

Use the original plain recent-prior width-192 models at step 2,048, starts 50111–50116 and four orders with dot and radial scoring. Keep the original development temperatures and frozen head choices. For each model and layer the two selected heads are first and last under ascending stable sort by recent mass across the original eight development windows and all 150 queries. Never reselect heads on PNNL. Exchange both directions within the same 512 adjacent report pairs (i with i XOR 1). Each report contributes 150 targets.

Intervene in one layer at a time. All later operations run normally. For a remote exchange, hold the recipient attention weights fixed and replace only values at keys j ≤ t−3 with the partner's at the same index in the selected head. The raw intervention and baseline are those of the prior study.

Let z be the recipient attention output **after** the output projection, immediately before residual addition. For each query compute d_L and d_M as the differences of projected outputs under the raw least-local or most-local exchange versus z. Subtract in float64. Set r = min(‖d_L‖₂, ‖d_M‖₂). The matched vector for head h is d_h times r/‖d_h‖₂ for positive norm and zero otherwise. If either edit vanishes, both matched edits vanish. This controls the size of the input to the downstream residual computation. It leaves individual head computations, directions and later nonlinear responses free to differ.

For the direction control, generate a single permutation of 192 coordinates from PCG64(51171), then signs 2 × integers(2,size=192,dtype=int64) − 1. Use new[j] = sign[j] × matched[perm[j]] for both heads in all fits and layers. The shared orthogonal transformation preserves the two lengths and the angle between the edits. Add each matched or scrambled vector to z in float64 and cast back to model precision before residual addition. Norm equality holds before this rounding. One fixed transformation cannot characterize all unrelated directions. It can move edits outside the head's normal output subspace.

Suppress remote keys separately in each of the two selected heads by renormalizing softmax over visible recent keys (current and up to two previous positions). Also suppress all three heads together as in the original study. The middle head enters the joint intervention only. Joint effects need not sum across heads. Suppression measures benefit relative to redistributing weight onto recent values. Foreign report exchanges can create distribution shift. A cost of exchanging values does not establish net predictive benefit.

Require verified original fits, unchanged head selections and frozen calibrations. Check own, both original remote exchanges and original all-head suppression per report against the earlier receipts within 1e−10 absolute tolerance. Independently compare all four control means per fit and layer against archived cells. Stop if any checks fail.

## Tests

For each scorer and layer measure costs in calibrated NLL per target and mean natural log rank as edited minus own. Positive costs mean the unedited model predicted better. Register nine costs and six additional effects.

* Raw exchange, matched exchange, signed-permutation sham and suppression in each extreme head, plus all-head suppression.
* Four gaps, each the least-local cost minus the most-local cost for the same intervention.
* Attenuation is the raw gap minus the matched gap. Specificity is the matched gap minus the sham gap.

Compare layer two minus layer one directly for raw gap, matched gap, specificity and suppression gap. Average both exchange directions per pair before resampling, including suppression and baseline. Draw 50,000 paired Cartesian bootstrap replicates with replacement via PCG64(51377). Draw int64 indices for all starts, then orders, then pairs in row-major order. Include every combination with multiplicity. Apply the same draws to all arms. Use linear percentile limits at 0.025/136 and 1−0.025/136 jointly across 120 layer-specific and 16 cross-layer tests. Intervals condition on this panel, head selection, fixed pairings and single permutation.

Require adjusted lower bounds strictly positive for both metrics, mean NLL effect ≥0.001 nats per target, positive means on both metrics in every order and at least five common starts. Reverse for negative effects. Otherwise unresolved.

* Persistence requires positive raw and matched gaps. Directional specificity additionally requires positive specificity. Require positive matched least-local cost to call this an adverse matched perturbation of the least-local head.
* Positive attenuation supports a smaller gap after matching. Failure to resolve the matched gap cannot prove a pure scale effect. A residual gap can coexist with attenuation.
* Call benefit relative to suppression separately for each selected head and jointly using the corresponding positive costs. Claim preferential benefit in the least-local head only with positive least-local suppression cost and positive suppression gap.
* Require both scorers for a shared conclusion. Claim a larger positive layer-two effect only with a positive layer-two estimate passing its gate and a positive corresponding layer difference passing its gate. No width, scorer superiority, predictive promotion or independent transfer claim.

## Descriptive geometry

Report means across all evaluated queries including the first three without remote keys. Show raw projected norms, common minimum, mean applied scale per head and fraction of total projected length retained per head (ratio of means). Show the fraction where both norms exceed 1e−10, and mean cosine over those queries. The cutoff applies to reporting only. Omit ratios with denominators ≤1e−10. Report by fit and by scorer and layer. Geometry summaries are descriptive and do not select models or change the tests.
