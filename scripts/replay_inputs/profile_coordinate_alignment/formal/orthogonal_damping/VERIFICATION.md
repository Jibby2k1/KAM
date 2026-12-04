# Shrinking a held correction while preserving geometry

The archived late moves had \(R=\langle y-x,Qx-x\rangle_F>0\) and \(2R<D=\|Qx-x\|_F^2\). Along the ordinary chord, positive sufficiently small movement reduces held SSE. The exact gain decomposes as
\[
 G_{\rm chord}(\alpha)
 =2\alpha R-\alpha^2D
 =\alpha G_{\rm full}+\alpha(1-\alpha)D .
\]
For equal-norm endpoints, \(\|(1-\alpha)x+\alpha Qx\|^2=\|x\|^2-\alpha(1-\alpha)\|Qx-x\|^2\). Thus the extra gain term is exactly the prediction-norm contraction. Since the archived full gains are negative, a helpful straight-chord damping overcomes a negative scaled full gain through this positive contraction term. With a common linear map, the same identity applies to every pair difference. Strict interior damping preserves distance only on directions left fixed by \(Q\).

## Two exact constrained objectives

Write \(B_\alpha=(1-\alpha)I+\alpha Q\). Its polar factor minimizes the weighted squared distance
\[
 (1-\alpha)\|U-I\|_F^2+\alpha\|U-Q\|_F^2,\qquad U^\top U=I.
\]
Expanding this objective gives \(\|U-B_\alpha\|_F^2+\alpha(1-\alpha)\|Q-I\|_F^2\). For \(0\le\alpha<1/2\), the reverse triangle inequality gives \(\|B_\alpha v\|\ge(1-2\alpha)\|v\|\). In finite dimension \(B_\alpha\) is therefore invertible. Its polar factor \(B_\alpha(B_\alpha^\top B_\alpha)^{-1/2}\) is unique and continuous on that interval. It stays in the identity component of the orthogonal group. A symmetric orthogonal \(Q\) has eigenvalues \(+1\) or \(-1\), so \(B_\alpha\) is then positive definite and its polar factor is exactly \(I\) on the entire interval. A \(-1\) eigenvalue makes the chord singular at \(\alpha=1/2\).

For centered fitter rows and common positive prediction scale \(s\), let \(C_f=X_f^\top Y_f\). Adding the identity penalty \(\tau\|U-I\|_F^2\) to fitted SSE over orthogonal \(U\) is exactly equivalent, up to a constant and a positive multiplier, to maximizing
\[
 \langle s C_f+\tau I,U\rangle_F .
\]
This uses equal Frobenius norms of the orthogonal candidates and identity. An SVD of \(sC_f+\tau I\) yields its polar maximizer, since each rotated diagonal entry of an orthogonal competitor is at most one and all singular values are nonnegative. Positive singular values for every direction make this optimum unique. At a singular matrix, a completion must be specified. The anchor guarantee \(\tau>s\|C_f\|_{\mathrm{op}}\) suffices for invertibility. Applied to the full cross matrix, this penalty defines a different fitted estimator from the original archived truncated-map completion.

## Local limitation and a counterexample

For a differentiable orthogonal path \(U(0)=I\), differentiating the Gram identity yields \(K+K^\top=0\) for \(K=U'(0)\). The first derivative of the held SSE gain is \(2s\langle C_h,K\rangle_F\), so only the skew part of the held cross matrix contributes. Expanding the polar at identity gives
\[
 \operatorname{polar}(I+\alpha A)
  = I+\alpha\,\operatorname{skew}(A)+O(\alpha^2).
\]
For the projected chord \(A=Q-I\), the sign to check locally is therefore \(\langle C_h,\operatorname{skew}Q\rangle_F\). For a large identity penalty, first-order motion comes from \(\operatorname{skew}C_f\). Neither sign follows from positive ordinary chord alignment. A zero skew derivative still leaves second-order behavior unresolved in general.

Take held rows \((1,\pm1)\) and later rows \((1/2,\pm1)\) relative to frozen fitter centers. Their pair distance is exactly 2 at both times. The held cross matrix is \(\operatorname{diag}(1,2)\). Identity globally minimizes held error over all orthogonals because each diagonal entry is at most one and the cross-trace weights are positive. The map \(Q=-I\) could be fitted exactly on independent centered fitter rows paired with their negatives. Held SSE is \(1/2\) for \(I\) and \(25/2\) for \(-I\), with \(R=2,D=16\). The chord at \(\alpha=1/8\) gives \(3I/4\) and SSE \(1/4\). No geometry-preserving path can improve that held fixture, even though it sits in dimension two and the full fitted map is a proper rotation.

The already published \(R,D\) and held full-map trace change do not separate symmetric from skew contributions. A fixed, no-new-fit diagnostic could replay the signed tangent overlap for each old frozen \(Q\), with all fit/fold cells retained. That would be a retrospective geometry test. A held scale search or a new identity-penalized fitter needs its own prospective evaluation. The claims here are exact mathematical implications and an invented example.

## Lean scope and replay

The module checks the two-anchor objective, contraction and gain identities, identity-penalty cross-trace, lower norm bound, symmetric/skew pairing cancellation, and the two-dimensional held fixture. The polar existence, smooth expansion and derivative arguments above are analytic prose. Run `sh check.sh /path/to/built/mathlib /absolute/path/to/lean` to verify Lean 4.23.0 with warnings treated as errors and to compare the exact axiom audit.
