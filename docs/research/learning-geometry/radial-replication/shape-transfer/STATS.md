# Does the shape of the reciprocal edit transfer to CORDIS?

Freeze this analysis before opening CORDIS results. The earlier exploratory PNNL analysis motivates the interpolation and cutoffs. Use the frozen development maps and paired recipient fits at widths 192 and 384 with dot and radial scoring. Give the four settings equal weight. Each has six starts 50111–50116 and four orders. Each fit pair contains CC and CS recipients. These 96 pairs share starts, orders and data. Each CORDIS project contributes an equal-weight 150-target window. This tests the shape of the intervention on another source, conditional on the trained models, one development panel and one fixed conjugation per width.

## Two predictions of the half step

Let L(t) be calibrated NLL per target for the same fitted reader and project with chord step t measured from the unaligned donor. For the fitted map and its conjugated control separately, define

    G(t) = L(0) − L(t)
    S = −L′(0)
    E = (G(+1) + G(−1)) / 2
    linear half-step prediction = S/2
    quadratic half-step prediction = S/2 + E/4

The half-step observation enters only the errors. E measures the even contribution of the two endpoints, including higher even orders. It is not a direct measurement of a Hessian. The endpoints themselves use project losses. This is within-project interpolation and cannot establish label-free prediction. Require receipt verification and identical t=0 losses between maps. Retain every verified cell.

For each prediction define error as predicted minus observed gain at t=0.5. Compute two MAEs per prediction.

* Reader MAE averages each fitted reader's errors across projects first, then takes absolute values and averages across fitted readers.
* Project MAE takes absolute values within each reader and project first, then averages across projects and readers. This prevents cancellation across projects.

At each level use 1 − quadratic MAE / linear MAE, a ratio of pooled means. The practical transfer threshold is a reduction strictly greater than 90% at **both** levels in each map. A large reader-level improvement alone can hide large project-level errors.

## Reciprocal cancellation

Within each fitted pair, first average a proposed gain over projects for each recipient, giving a and b. Define C = 1 − mean(|a+b|) / mean(|a|+|b|), averaging across pairs after taking absolute values. Compute C for the measured full gain G(+1), the slope S, and the approximation S+E. The denominator is specific to each proposed gain. Negative values of the gains are retained. High cancellation does not imply better predictions.

## Ten jointly adjusted comparisons

For each map test reader and project MAE reductions against 0.90, the absolute discrepancy |C(full) − C(S+E)| against 0.05, and the signed discrepancy C(full) − C(S) against zero. Also test aligned minus conjugated cancellation at full step and for the slope. The two signed within-map discrepancies are diagnostic. The remaining eight criteria form a conjunction.

Use PCG64(51977) with 50,000 common paired Cartesian bootstrap draws. Draw int64 indices with replacement for all starts (50,000 × 6), orders (50,000 × 4) and master funding calls (50,000 × 166), in that order and row-major. Keep all projects in a call together, with multiplicity, dividing by the number of sampled projects in that draw. Use the checksum-verified identifiers in ../xpieceheadtransfer-v1/intake/fresh-group.npy. Keep both scorers, widths, maps, recipients and steps paired. Recompute reader means, absolute values, cancellation and ratios within each draw. Calls are a minimum clustering unit. Dependence across related calls may remain.

Use two-sided linear percentile endpoints at 0.025/10 and 1−0.025/10. A denominator at or below 1e−10 nats per target leaves the corresponding statistic undefined. If the estimate or any draw is undefined, report the count and make no decision for that statistic. Keep the ten-test adjustment. Absolute discrepancy is folded at zero. Only its upper bound is relevant to meeting the tolerance.

Require both maps' two reduction lower bounds above 0.90, both absolute discrepancy upper bounds below 0.05, a strictly positive lower bound on the full aligned-minus-control contrast and a strictly negative upper bound on the slope aligned-minus-control contrast. Failure to clear any bound leaves the joint prediction unsupported. An interval strictly beyond a threshold on the wrong side counts against that criterion. Report either direction of the signed diagnostic only if its interval excludes zero. Report per-setting summaries descriptively. No claim of equivalence from an unresolved difference, exact quadratic structure, universal transfer or predictive promotion.
