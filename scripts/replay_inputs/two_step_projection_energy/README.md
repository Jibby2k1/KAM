# Two-step projection energy in two dimensions

For a real coordinate pair \(z\), a row \(q\), and step size \(\eta\), let \(M_qz=z-\eta(q\cdot z)q\). The exact energy drop is

\[
\|z\|^2-\|M_qz\|^2
=\eta(2-\eta\|q\|^2)(q\cdot z)^2.
\]

If \(0\le\eta\le1\) and both rows have norm at most one, the total drop over rows \(q_0,q_1\) is at least \(\eta[(q_0\cdot z)^2+(q_1\cdot M_{q_0}z)^2]\). The effective measured second row is \(M_{q_0}q_1\). It differs from \(q_1\) by a multiple of \(q_0\), so the determinant of the measured rows is \(D=\det(q_0,q_1)\).

Let \(A\) have the two measured rows, \(G=A^\top A\), and \(T=\operatorname{tr}G\). The checked polynomial identity is

\[
T\|Az\|^2-D^2\|z\|^2 = \|Gz\|^2.
\]

For \(T>0\), this gives \(\|Az\|^2\ge(D^2/T)\|z\|^2\). The two measured rows have combined trace at most two, giving a total two-step energy drop of at least \(\eta D^2\|z\|^2/2\), including degenerate rows. [Lean source](TwoStepProjectionEnergy.lean)

## Two-coordinate slope

For \(e^+=e-\tau p_x\) and \(y^+=y+\tau p_y\) with \(p_y\ne0\), the exact invariant is \(e+(p_x/p_y)y\). The same intercept holds through a varying finite update sequence if all directions have a common ratio. With \(\tau=\eta e\), nonnegative \(e,\eta,p_x\), positive \(p_y\), and \(\eta p_x\le1\), the step decreases or preserves \(e\) and increases or preserves \(y\).

The scope is exact real-coordinate algebra, fixed scalar measurements per step, and the explicit two-step update. [Related scheduled projected-read proof](../scheduled_projected_read/README.md)

## Verification

Lean 4.23.0 verified sixteen theorems with warnings treated as errors. The axiom report uses only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/two_step_projection_energy/check.sh "$mathlib" "$lean" "$lake"
```
