# Why can a change of coordinates alter the first AdamW update?

A paired feature vector h has two entries. The readout adds W h to a query. For an orthogonal matrix R, we can instead store U = W R and compute U Rᵀ h. The model represents exactly the same functions because R Rᵀ is the identity.

If G is the gradient in the original coordinates, the gradient in U is G R. With ordinary gradient descent, rotating the step back gives G R Rᵀ = G. Global norm clipping also sees the same norm. At a zero readout there is no weight decay contribution.

At the first bias-corrected AdamW step each clipped scalar gradient g contributes a direction

    f(g) = g / (|g| + ε).

This is applied separately to each coordinate. Rotating back yields f(G R) Rᵀ, which can differ from f(G).

## A concrete example

Take a row gradient (3, 1). For intuition neglect ε. Its two positive entries produce a direction (1, 1), entirely in the sum mode. In the 45° basis the gradient is (4/√2, −2/√2). The signs are (1, −1) and rotating back gives (√2, 0). It devotes equal squared norm to the sum and difference modes.

In fact, for the 45° feature rotation and zero ε, every row with both rotated gradients nonzero gives exactly 50% to the sum. This follows because the two normalized magnitudes are both one. With finite ε, the difference between normalized positive magnitudes a and b is ε(a−b)/((a+ε)(b+ε)). Tiny gradients and exact zeros matter. A 50% result alone therefore cannot show that the network discovered balanced features.

[Lean algebra](Basis.lean) · [Axiom audit](Basis.log). These statements check rotation and norm identities, the two squared components, the nonzero sign limit and finite-ε difference. The optimization argument uses the first-step AdamW formula. It makes no assertion about later moments or convergence.
