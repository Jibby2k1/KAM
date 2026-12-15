# Which part of a learned bend helps after one update?

Imagine rotating two query coordinates together through 90°. The radius stays the same. Two perpendicular absolute projections trade places. That gives a way to switch the sign of one learned component while holding the others fixed.

![Effect of the learned readout on the next training batch](quarter.png)

At initialization the readout is zero. Train for one update and copy **only the new readout coefficients** into an untouched decoder. On the next training batch the original random perpendicular model saved 3.420 millionths of a nat per token. Keep just its angular mean at each radius and it still saved 3.305. The part that changes sign after a quarter turn contributed 0.093 [0.054, 0.142] when added last.

Subtracting the first batch's mean features before learning changed the picture. The same directional contribution reached 0.783 [0.550, 1.052], while the radius-only saving fell to 0.518 and the total to 1.355. With diagonal projections the directional effect moved from 0.098 to 0.829. All 16 starts favored including that component in all four settings. Ratios between conditions are descriptive. The effects measure the first readout step, far too early to claim better pretraining.

## A worked decomposition

Write x and y for the two absolute projections, p and q for their learned output weights, m for their common angular mean at the observed radius and c for any subtracted output constant. For one output coordinate,

    p x + q y − c = r + u + v
    r = (p + q)m − c
    u = (p + q)((x + y)/2 − m)
    v = (p − q)(x − y)/2.

For p = 3, q = 1, x = 2, y = 0, c = 0, the response is 6. After rotation it is 2. The half-difference is 2 and the half-sum is 4. That 4 includes both the angular mean and a directional remainder that survives the rotation.

The [four Lean results](Quarter.lean) establish the feature swap, decomposition, uniqueness given r and cancellation of the energy cross term when averaging a pair of orientations. [Axiom audit](Quarter.log). On actual unpaired queries the cross term need not vanish. The ratio Σv² / Σ(u² + v²) ranged from 74.5% to 78.4% without centering and 95.9% to 96.4% with it. This measures the division of directional energy, excluding r. A large share can coexist with a tiny effect on loss. Intervening in both blocks also changes what the second block sees, so the loss differences need not add.

## Scope and checks

The original exact HPG replay stopped before outcomes when the CPU initialization hash differed. We then specified a separate CPU replication with local initialization, gradients, AdamW and first-batch centering. We verified repeat CPU initialization, archived training order and initial projections, calibration means within 2.39 × 10⁻⁷, the readout step against its gradient formula, prefix controls on the first paired start, explicit rotation, reconstruction and restoration. Initial projections stay fixed for these interventions, excluding their optimizer weight decay. No HPG coefficients were transferred.

Each of 16 paired starts uses 32 windows × 150 targets in the second batch. The 100,000 bootstrap draws resample starts including their batch orders, conditional on this corpus. Intervals adjust for 20 comparisons by Bonferroni. Direction requires an interval excluding zero and 13 agreeing starts. A separate calculation using draw multiplicities reproduced the 20 intervals. No fresh test set was opened.

[Millionths saved per token](scores.csv) · [Energy and normalized cross term](energy.csv) · [Plot](plot.py). O and P mean random perpendicular and diagonal. N and C mean original and centered. Full and radial compare to zero readout. Add v and add u compare to removing that component. The flip comparison reverses v.
