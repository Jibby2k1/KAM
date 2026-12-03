# E761 · A sharp certificate for the principal score direction

Fix finite slots and Euclidean write coordinates, nonnegative stock weights \(p_i\), and value-coordinate vectors \(V_i\) already chosen for the score subspace under study. Define \(C h=\sum_i p_i V_i h_i\). E759 checks \((C^*u)_i=V_i^\top u\) and \(G=CC^*=\mathbb E_p[V_iV_i^\top]\). This package checks the associated optimization result.

For \(\lambda\geq0\), assume the exact Rayleigh upper bound
\[
  u^\top G u\leq\lambda\|u\|_2^2\qquad\text{for every }u.
\]
For a score with \(\|h\|_p^2=\mathbb E_p h_i^2\le1\), apply weighted Cauchy–Schwarz to \(\langle C^*Ch,h\rangle_p\). It gives \(\|Ch\|_2^2\le\sqrt{\lambda\|Ch\|_2^2}\) and therefore \(\|Ch\|_2^2\le\lambda\). If a unit eigenvector \(u\) satisfies \(Gu=\lambda u\) at \(\lambda>0\), the score
\[
  h_i=(C^*u)_i/\sqrt\lambda
\]
has unit stock RMS and \(Ch=\sqrt\lambda\,u\). This realizes the upper bound. The explicit score is centered when every selected value component is centered. It stays orthogonal to each comparison direction orthogonal to all those components.

For a centered affine key span or its orthogonal complement, choose the corresponding projected value-coordinate functions as in E759. This result takes the Rayleigh upper bound and exact eigenpair as assumptions. A floating-point singular decomposition proposes a direction for physical testing; the numeric tolerance checks in such a run have their own scope.

Run `./check.sh /path/to/mathlib /path/to/lean /path/to/python3.11` with pinned Lean 4.23.0 and Mathlib v4.23.0. The checker verifies the inherited E759 source, rebuilds with warnings as errors, audits six public theorem statements, and replays independent exact rational two-dimensional rotation fixtures.
