# When does auxiliary supervision help the next token?

**Adding an auxiliary gradient can improve the predicted decrease at a fixed learning rate by making the step longer. When the update length is matched, the native gradient already achieves the best local decrease.** An auxiliary objective could still help through future learning, curvature or generalization. A single first-order calculation cannot establish those effects.

![Same learning rate compared with equal length for three auxiliary scales](angle.svg)

## Geometry

Fix the current next-token gradient g and training-only auxiliary gradient a on the same finite parameter coordinates. Let P be a fixed diagonal matrix with strictly positive entries. For ordinary gradient descent take P = I. Define ⟨g,a⟩ = gᵀPa, G² = ⟨g,g⟩, A² = ⟨a,a⟩ and c = ⟨g,a⟩/(GA). Assume G and A are positive. Use u = g + λ(G/A)a with λ ≥ 0. This makes the auxiliary term λ times the native norm in this metric. A raw loss coefficient β ≥ 0 instead yields λ = βA/G.

The first-order next-token loss change for a parameter step −ηPu is −ηgᵀPu. For η positive the fraction of the native predicted decrease retained is

- **Fixed learning rate** • 1 + λc. For λ positive this beats native exactly when c is positive. It remains descent for every c when λ < 1.
- **Equal length** • (1 + λc)/√(1 + 2λc + λ²). Divide the step by the denominator. Physical parameter length here is measured in P⁻¹, which is Euclidean for P = I. This fraction is the cosine of the turn from the native direction.

For 0 ≤ λ < 1 the denominator is strictly positive. The equal-length fraction lies between **√(1−λ²) and 1**. The lower bound is attained at c = −λ. For example, at λ = 0.5 the worst retained decrease is 86.6%. The upper bound is attained exactly for λ = 0 or c² = 1. Full opposition can therefore slow the original step yet leave its normalized direction unchanged. At λ = 1 and c = −1 the blend vanishes, so do not normalize it. If a is zero, use the native step. If g is zero, every direction has zero native first-order change.

## Why the metric matters

For g = (1,1) and a = (2,−1), raw alignment is +1. Under P = diag(1,4), it is −2. The sign of the marginal effect flips. In a second example take g = (1,1) and an already scaled auxiliary term b = (0.5,−1.2). Its squared norm 1.69 is smaller than 2. Yet for P = diag(1,10), gᵀP(g+b) = −0.5. The step −P(g+b) gives first-order **ascent**. A Euclidean norm cap alone does not guarantee descent under unequal scaling.

## What an Adam comparison needs

The fixed diagonal model assumes a common P and no independent momentum term. Adam carries first moments and its second moments depend on the incoming gradients. Even starting from identical state, auxiliary supervision can alter both. For a diagnostic, copy the same parameters and optimizer state and use identical batches and stochastic draws. Form the actual signed parameter changes for the native and auxiliary arms, including clipping, moments, bias correction and weight decay. Compare gᵀ(Δaux − Δnative). A negative value favors auxiliary for that local linearization. Also compare equal-length moves with an explicit metric, skipping zero moves. Native Adam need not be the steepest direction in that metric. Measure held-out loss separately.

## Audit and limits

[Auxiliary.lean](Auxiliary.lean) proves the finite real-vector identities, angle and equality conditions, two sign examples, zero-vector identities and realized-step contrast. The gradient interpretation assumes the ordinary differentiable loss linearization. The formal results cover fixed positive diagonal preconditioners. They do not verify an optimizer, finite learning rate, actual training run or validation gain. The curves are evaluations of the formulas. No model was fit.

Run `lake env lean -DwarningAsError=true Auxiliary.lean` with Mathlib v4.23.0 and `python3 -B figure.py` to recreate the figure. [Lean 4.23.0 audit](audit.log) passed with warnings treated as errors. All 16 declarations use only propext, Classical.choice and Quot.sound.
