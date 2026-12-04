# Exact descent geometry for a fixed low-rank write basis

Let the effective up map be \(W=W_0+BA\). Here \(B\) is a fixed basis, \(A\) is the trainable coefficient matrix, and \(G\) is the ambient derivative of a scalar loss with respect to \(W\) at the current state. The Frobenius pairing with an effective perturbation \(BD\) equals the coefficient pairing \(\langle B^\top G,D\rangle_F\). Thus one Euclidean coefficient step gives the exact map increment

\[
\Delta W=-\eta BB^\top G.
\]

When \(B\) has orthonormal columns, \(BB^\top\) projects each column of \(G\) into the allowed write space. The linearized loss change is \(-\eta\sum_j\sum_k (B^\top G)_{kj}^2\). Changing coordinates to \(BQ,Q^\top A\) with orthogonal \(Q\) leaves the updated effective map and Frobenius gradient norm unchanged. This also covers a scalar step size based on that gradient norm, including a common scalar clipping rule. AdamW’s per-coordinate preconditioner changes the geometry and requires a separate analysis. [Lean source](SameRankDescent.lean)

## Why a witness covariance need not choose a useful update

For read rows \(t_i^\top\) and loss-covector rows \(g_i^\top\), the shared linear write receives the paired cross-moment \(G=\sum_i g_i t_i^\top\). Consider six one-coordinate reads \((1,-1,1,-1,1,-1)\), paired with two-dimensional witness covectors \((2,0),(2,0),(-2,0),(-2,0),(0,1),(0,-1)\). Both means are zero. The unnormalized centered witness covariance is \(\operatorname{diag}(16,2)\), and a zero editorial covector leaves it unchanged. Its unique leading line has unit direction \((\pm1,0)\). The paired cross-moment is \((0,2)^\top\), because both high-energy gradient pairs cancel against opposite inputs and the other two reinforce. At the first line the shared coefficient has zero gradient. The perpendicular line attains squared coefficient gradient four. Lean proves both the explicit moments and the strict maximizing lines over all real unit vectors.

The example isolates information in the paired frozen features that the centered witness-covector covariance loses. The comparison of fitted bases, transfer to new data, and finite changes in a nonlinear loss require separate measurements. The exact map increment assumes a fixed \(B\), a single scalar Euclidean step and real arithmetic. Mixed-precision and routing effects require their own checks.

## Reproduction

Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87` checked all 17 statements with warnings as errors, using the cached Mathlib v4.23.0 modules associated with `37df177aaa770670452312393d4e84aaad56e7b6`. The exact audit for every statement lists `propext`, `Classical.choice`, and `Quot.sound`. [Axiom audit](lean-axioms.txt)

```sh
sh check.sh /path/to/cached/mathlib /path/to/lean-4.23.0/bin/lean
```
