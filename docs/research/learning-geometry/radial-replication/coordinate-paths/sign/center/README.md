# Centering a target loss contrast by the model's own prediction

**The expected disadvantage of erasure can differ from its disadvantage on the observed target.** Subtracting the former gives a signed residual with an exact model-based reference point. A positive residual means the target penalizes erasure more than the unedited model predicted relative to the controls.

## One fixed prediction context

On a finite outcome set let p be the unedited distribution, e the erased distribution and r,s the two control distributions. All four are strictly positive and normalized. Use natural logs. Define

    D(y) = −log e(y) + [log r(y) + log s(y)] / 2
    K(p) = KL(p ‖ e) − [KL(p ‖ r) + KL(p ‖ s)] / 2
    C(y) = D(y) − K(p).

The same weights apply to the two **losses** and the two KL divergences. Combining the probabilities before taking logs would change the statistic. The KL direction starts at the unedited distribution. The log p terms cancel, giving Eₚ[D] = K(p) and Eₚ[C] = 0 exactly. These identities require neither small edits nor matched sensitivities.

For another normalized law q, including a point mass, the expected residual is

    E_q[C] = Σᵧ (q(y)−p(y)) D(y).

For strictly positive q this also equals K(q) − K(p), with e,r,s held fixed. A nonzero expected residual therefore reflects the part of the mismatch between q and p that aligns with this particular contrast. Zero does not imply q = p. One realized target can have a nonzero residual even when q = p.

## Size of the residual

Define V = Eₚ[C²]. Lean verifies V = Eₚ[D²] − K(p)² and the weighted Cauchy–Schwarz bound

    (E_q[C])² ≤ V · Σᵧ (q(y)−p(y))² / p(y).

The multiplier of V is the Pearson chi-squared divergence of q from p. A small V limits the possible mean residual when that divergence is controlled. The inequality supplies no estimate of the unknown outcome law.

## Scope and verification

Apply this identity per context with the edits held fixed before observing the target. In a paired analysis use the same recipients and weights for both terms. If the controls or inclusion rule depend on the target, the fixed-context identity alone does not justify zero expected residual under selection. No causal interpretation follows from centering, and the centered statistic should remain distinct from any registered primary contrast.

[Proof](Centered.lean) · [Audit](audit.log). Run `lake env lean -DwarningAsError=true Centered.lean` with Mathlib v4.23.0. Lean 4.23.0 compiled six theorems with warnings as errors. Only propext, Classical.choice and Quot.sound appear. No model outcomes were read and no jobs were submitted.
