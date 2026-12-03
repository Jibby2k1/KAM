# E759 · The score-to-write operator

Fix a finite slot bank, a normalized nonnegative stock row \(p\), and vectors \(V_i\) in a finite Euclidean output space at a specified intervention site. Let \(R_i=V_i-\mathbb E_p V\). For a score direction \(h\) define

\[
  C h=\mathbb E_p[R_i h_i].
\]

This is the derivative at zero of the normalized exponentially tilted write. For an output direction \(u\), its adjoint under the stock-weighted score pairing is \((C^*u)_i=R_i^\top u\). Thus

\[
  CC^*=\mathbb E_p[R_iR_i^\top]
       =\mathbb E_p[V_iV_i^\top]-\mathbb E_p[V_i]\mathbb E_p[V_i]^\top .
\]

Lean verifies the adjoint identity, covariance identity, positive semidefiniteness and conversion to ordinary Euclidean coordinates by multiplying by \(\sqrt{p_i}\). The latter identifies the numeric operator on positive-mass slots with the matrix whose columns are \(\sqrt{p_i}R_i\). Standard finite-dimensional singular-value theory then identifies the operator's squared singular values with the covariance eigenvalues.

## Restricted directions

Project every centered value coordinate onto a common linear score subspace in the weighted pairing, for example the centered affine key span. Denote the resulting value-coordinate functions by \(A\), and the residual by \(B\). Given this orthogonal split, any score orthogonal to the span writes using \(B\) alone, and the adjoint computed from \(B\) lies in the orthogonal complement. For all output directions the two covariance matrices add to the full covariance, and the restricted operator's Gram is \(\mathbb E_p[B_iB_i^\top]\). The package verifies the identities from the coordinate orthogonality assumption. The chosen numerical projection and its retained rank enter the empirical experiment separately.

A linear map \(L\) after the write replaces \(R_i\) by \(LR_i\) and the Gram by \(L(CC^*)L^\top\). This covers a frozen suffix Jacobian or a linear Fisher whitening at the level of a local derivative. Such a map measures local predictive-distribution movement. Target alignment and non-smooth routing are separate empirical questions.

## Finite remainder

Write \(Z(t)=\mathbb E_p e^{t h}\) and \(H_i(t)=e^{t h_i}-1-th_i\). For the tilted write \(U(t)\), the exact finite identity is

\[
  U(t)-U(0)-t C h
   = \frac{\mathbb E_p[R_i H_i(t)]}{Z(t)}
       +\left(\frac{t}{Z(t)}-t\right) C h .
\]

This gives a coordinatewise separation of the exponential remainder and the normalization correction. Lean verifies positivity of \(Z\), the finite identity, and the actual derivative at zero. These identities assume a fixed bank and support during the score tilt, with the suffix linearization applied separately.

## Replay

Run `./check.sh /path/to/mathlib /path/to/lean /path/to/python3.11` with built Mathlib v4.23.0 commit `37df177aaa770670452312393d4e84aaad56e7b6` and Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`. The checker rebuilds with warnings treated as errors, verifies the 18 public axiom reports, and replays independent exact rational fixtures.
