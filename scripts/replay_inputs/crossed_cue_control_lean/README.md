# The crossed cue products share a joint interaction

Write the four independent, balanced current signs as \(a,b,c,d\). The assigned teacher products are \(A=ab\) and \(B=cd\). The crossed control supplies \(C=ac\) and \(D=bd\). All four individual products have the same marginal sign frequencies.

Lean verifies an exact bijection from the original sign assignment to \((a,A,C,D)\). The inverse recovers \(b=aA\), \(c=aC\) and \(d=aAD\). At fixed \(a,C,D\), both assignments to \(A\) occur. The second true product is \(B=ACD\), so each true product is conditionally balanced. They share the joint relation \(AB=CD\).

For scalar weights \(u,v\), the teacher signal equals \(A(u+vCD)\). The conditional mean is zero and the exact mean squared risk of any fixed prediction \(p\) is

\[
(u+vCD)^2+p^2 .
\]

In the concrete case \(u=v=1\), conditional variance is 4 when the two crossed signs agree and zero when they disagree. The crossed auxiliary model therefore sees matched balanced products with no first-moment signal from those products alone. It still shares joint structure with the teacher and receives the scalar training responses. This proof identifies the control's information boundary. Training behavior and held generalization require the matched experiment. [Balanced additive risk](../signed_teacher_risk_lean/README.md) · [Full four-cue expansion](../cue_walsh_decomposition_lean/README.md)

Lean and Mathlib 4.23.0 compile **13** public statements with warnings treated as errors. The [axiom record](lean-audit.txt) reports standard axioms. The independent [rational fixture](exact-fixture.json) verifies all 16 sign assignments, their eight conditional fibers and 512 conditional risk calculations.

```sh
./check.sh /path/to/built/mathlib /path/to/lean python3
```
