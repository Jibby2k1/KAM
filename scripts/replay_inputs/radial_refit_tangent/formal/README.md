# E694 Finite geometry of a fixed-key moment refit

For positive normalized weights \(p_i\), write \(\langle f,g\rangle_p=\sum_i p_if_ig_i\). The centered key scores generate a subspace \(X\). Let \(s\) project the centered extra logit \(h_c=h-\mathbb E_p h\) onto \(X\), and let \(w=h_c-s\).

The Lean development proves existence and uniqueness of the projection, positive covariance energy on independent centered key directions, and equality of matched score velocities when different coordinates generate the same span. For a differentiable normalized exponential path, Lean verifies the probability derivative directly. A differentiable fixed-key path with locally matched means and a centered score velocity in \(X\) then has velocity \(s\). The probability difference has derivative \(p_iw_i\) and zero total mass.

A fixed value read has derivative \(\langle w,v\rangle_p\). Only the centered value component orthogonal to the key span enters. The sharp unit-energy bound is \(\sqrt{\langle w,w\rangle_p}\), attained with either sign by the normalized residual. Reading the original \(h\) gives \(\langle w,w\rangle_p\). At any dose when two rows have the same mass and key means, every affine function of the keys has an exactly equal read. Orthogonality of an arbitrary fixed value gives a local statement about the derivative.

## Analytical steps for the study

Local existence and smoothness of the moment-refit path use the real implicit function theorem on a basis of \(X\). The moment Jacobian at zero is the covariance Gram operator. The Lean positivity and uniqueness results supply the finite algebra for this argument.

For normalized positive probability paths \(P,Q\) based at \(p\), the second differential of KL along their initial velocities is \(\sum_i(P'_0(i)-Q'_0(i))^2/p_i\). Lean proves that this Fisher quadratic in the tangent equals \(\sum_i p_iw_i^2\). The KL Taylor expansion and its little-oh remainder use ordinary real calculus and are outside the machine-checked statement. If that expansion holds, its quadratic coefficient is \(\sum_i p_iw_i^2/2\).

The proof concerns a finite fixed support, a freely chosen row-specific refit and a frozen value payload.

## Replay

Run with Lean v4.23.0 and built Mathlib v4.23.0.

    ./check.sh /absolute/mathlib /absolute/lean /absolute/python3.11

The replay verifies the source manifest, compiles with warnings as errors and replays the axiom audit. The separate E694 study fixtures supply the exact and high-precision numerical replays.
