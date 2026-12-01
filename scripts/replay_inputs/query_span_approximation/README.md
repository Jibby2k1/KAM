# Approximate query-span identification

Take fixed real linear maps \(W,W'\), their difference \(D=W'-W\), and a finite collection of fit queries \(x_i\) with span \(S\). For a test query \(q\), let \(q_S=P_Sq\) be its orthogonal projection onto \(S\) and choose coefficients \(c_i\) with \(q_S=\sum_i c_i x_i\). The observed changes are \(\Delta_i=D x_i\). Linearity gives \(Dq=\sum_i c_i\Delta_i+D(q-q_S)\). If \(D\) restricted to \(S^\perp\) has operator norm at most \(B\), then

\[
\lVert Dq\rVert\le
\sum_i |c_i|\lVert\Delta_i\rVert+B\lVert q-q_S\rVert
\le
\lVert c\rVert_2\left(\sum_i \lVert\Delta_i\rVert^2\right)^{1/2}
+B\lVert q-q_S\rVert.
\]

With a uniform fit error cap \(\varepsilon\), the first term can instead be bounded by \(\varepsilon\lVert c\rVert_1\). A global operator norm bound also supplies the residual budget. The inequalities apply to each exact synthesis, so another valid coefficient vector can give a tighter estimate. With an orthonormal fit design, \(\lVert c\rVert_2=\lVert q_S\rVert\). The bound separates synthesis conditioning from missing span coverage. [Lean source](QuerySpanApproximation.lean)

For \(\varepsilon>0\), the two fit queries \(e_0-\varepsilon e_1\) and \(e_0+\varepsilon e_1\) span the test query \(e_1\). The norm-one map \(D(x)=x_1\) changes the fit outputs by \(-\varepsilon,+\varepsilon\) and the test output by \(1\). The unique synthesis coefficients are \(-(2\varepsilon)^{-1},(2\varepsilon)^{-1}\), giving \(\ell^1\) leverage \(1/\varepsilon\) and squared \(\ell^2\) leverage \(1/(2\varepsilon^2)\). Both covered bounds are attained as \(\varepsilon\) decreases, with zero uncovered component.

For one fit direction \(e_0\), take independent nonnegative bounds \(\varepsilon\) on the fit output change and \(B\) on the restriction of \(D\) to \(\operatorname{span}\{e_0\}^\perp\). The scalar map \(D(x)=\varepsilon x_0+B x_1\) attains both budgets and gives change \(\varepsilon a+B b\) on \(a e_0+b e_1\) for \(a,b\ge0\). This sharpness example uses independent covered and orthogonal budgets. The theorems describe fixed linear output changes in exact real arithmetic. Applying them to downstream decisions requires a separate sensitivity bound for those computations.

## Verification

Lean 4.23.0 compiles both modules with warnings treated as errors. The thirteen-theorem audit of the extension uses only standard axioms. [Exact-span proof](../query_span_identifiability/QuerySpanIdentifiability.lean) · [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/query_span_approximation/check.sh "$mathlib" "$lean" "$lake"
```
