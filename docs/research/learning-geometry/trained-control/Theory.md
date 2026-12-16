# When does an interaction improve a prediction?

At a given prefix, compare the next-symbol scores of the original history (o), one edit (a), a second edit (b), and both edits (ab). If the edits act additively, we can reconstruct the original scores from the three edited histories. Write

    baseline = a + b − ab
    Δ = o − baseline
    p = softmax(baseline), q = softmax(o)
    G(y) = log q(y) − log p(y)

Positive G means restoring the native score vector reduced negative log likelihood for target y. All logarithms are natural. The analysis concerns a nonempty finite label set and finite real scores.

## The exact test

[Lean proofs](Interaction.lean) establish three distinctions.

1. **Which interactions are visible?** The native and additive probabilities coincide exactly when Δ is constant across classes. Arbitrary scalar offsets applied to the four vectors cannot change this criterion. The change in log odds of i versus j is Δ(i) − Δ(j).
2. **When does restoration help?** The exact gain is Δ(y) − Eₚ[Δ] − KL(p ∥ q). The target's extra score over the baseline expectation must exceed the divergence cost. This follows by writing G as the target's mixed difference minus a common change in log normalization. Averaging G under p gives −KL(p ∥ q), which identifies the common term.
3. **Does a visible interaction guarantee useful prediction?** Every visible interaction strictly helps some possible targets and strictly hurts others at the very same prefix. This follows from the two distinct probability vectors summing to one. Under any target distribution r the expected gain is KL(r ∥ p) − KL(r ∥ q). Its sign depends on the data. The gain is nonnegative under q and nonpositive under p.

## Two possible targets

Suppose the three edited vectors are all zero and the native vector is (log 3, 0). Then p = (½, ½) and q = (¾, ¼). The same mixed interaction saves log(3/2) ≈ 0.405 nats when the first target occurs and costs log 2 ≈ 0.693 nats on the second. This example illustrates why measuring the size or angle of the interaction alone cannot establish predictive value.

## Interpretation and verification

The comparison changes logits at the readout. A positive held-out mean supports predictive value relative to this reconstruction under the chosen edits. Interactions can arise from normalization, upstream transformations or unusual edited examples. Identifying an internal mechanism, generalization, or an advantage over a separately trained model requires additional evidence.

The 16 theorems, including supporting lemmas, were compiled standalone with Lean 4.23.0 and warnings treated as errors. The [axiom audit](proof.log) lists only propext, Classical.choice and Quot.sound. Run `lean -DwarningAsError=true Interaction.lean` in a matching Mathlib environment. The symbolic identities apply exactly to real-valued scores. Floating point computations and data handling require numerical checks.
