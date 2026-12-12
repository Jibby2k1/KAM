# Capacity or optimization?

For the present two-block decoder let B and A denote the key and query affine maps of one head, including bias. Write q=A(x), k=B(y), and let λ=exp θ. Before the common scale, the score is

    q·k − λ ‖k‖² / 2 = (q / √λ)·(√λ k) − ‖√λ k‖² / 2.

So positive per-head coefficients add no functions when both maps are free and the keys and queries have no other use. The change of coordinates need not preserve weight norms, clipping or weight decay. This argument excludes λ=0, tied maps, key normalization and input-dependent coefficients. It does not imply equivalence to ordinary dot attention.

## Which direction does the optimizer get for free?

Differentiating at fixed A and B gives the identity for any differentiable prediction loss L,

    ∂θ L = (⟨B,∇B L⟩ − ⟨A,∇A L⟩) / 2.

At θ=0, define w=(A,B) and u=(−A,B)/2 in the fixed radial parameterization. Ordinary gradient descent with an extra θ coordinate and common step η moves the effective weights by

    Δw = −η [I + u uᵀ] ∇L + O(η²).

This follows by expanding exp(±Δθ/2) to first order. Each head adds a positive semidefinite rank-at-most-one term. The component of the gradient parallel to u is amplified by 1+‖u‖². This relation assumes plain gradient descent without clipping or decay at the expansion point. AdamW uses coordinate-specific moment estimates and does not obey this update formula. A matched control for a learned θ is a reciprocal query/key scale parameter with the same initialization, optimizer state and decay. It gives the same forward function and gradients in real arithmetic, so any substantial difference would flag implementation or numerical effects. A learnable temperature is a distinct intervention.

## Numerical check

[gauge.py](gauge.py) includes weight and bias terms and tests the full causal decoder in float64 on synthetic data for seeds 1, 2 and 3. Coefficients 1/4, 1 and 4 give exact binary rescalings. The initial logits matched exactly, and the largest gradient identity error was 4.12 × 10⁻¹⁸. After a single matched clipped AdamW update the logit RMS gap between the two fixed, initially equivalent parameterizations was .00859–.00978. Allowing θ to train instead of freezing it at identical initial weights changed logits by .0000784–.0000919 RMS. Loss improvement was not tested. These synthetic checks establish neither a beneficial update nor a practical performance difference. See [output](gauge.log). [Lean](Gauge.lean) verifies the reciprocal score identity and rank-one operator algebra. It does not formalize the optimizer or the differentiation.

[One-step expansion](expansion.py) independently compares gradients of the two parameterizations at θ=0 on a single head. Halving the plain gradient step three times from 0.001 shrank the weight residual by factors of 3.99929 to 3.99995 across three initializations, consistent with the predicted second-order remainder. See [numerical residuals](expansion.log).
