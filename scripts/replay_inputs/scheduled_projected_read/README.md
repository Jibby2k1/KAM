# Convergence under moving orthogonal protection

Fix a read coefficient \(b\) and target \(y\). At step \(t\), let \(P_t\) be the orthogonal projection onto the complement of the protected old span. Write \(r_t=\langle b,w_t\rangle-y\) and apply the plain projected update \(w_{t+1}=w_t-\eta_t r_tP_tb\). The span and step size can change along the realized path.

Set \(\alpha_t=\eta_t\|P_tb\|^2\) and \(A_T=\sum_{t<T}\alpha_t\). Lean verifies the exact single-step multiplier and full finite product.

\[
r_{t+1}=(1-\alpha_t)r_t,\qquad
r_T=r_0\prod_{t<T}(1-\alpha_t).
\]

In the nonoscillating regime \(0\le\alpha_t\le1\), the magnitude is bounded by \(|r_0|e^{-A_T}\). Unbounded cumulative strength is sufficient for convergence to zero. In particular, per-step gains may become small if their cumulative sum still grows without bound.

If \(0\le\alpha_t\le q<1\), the residual magnitude is also at least \(|r_0|e^{-A_T/(1-q)}\). When \(A_T\le B\) for every \(T\), this yields a uniform lower floor \(|r_0|e^{-B/(1-q)}\). For a nonzero initial residual, the floor rules out convergence to zero. A step with \(\alpha_t=1\) solves the scalar residual exactly, so the floor requires the strict uniform gap. [Lean source](ScheduledProjectedRead.lean)

The results apply to an exact scalar read on any realized schedule with well-defined orthogonal projections, including finite Euclidean value space. The formulas track the new read's residual. Old-read drift under changing protected spans has a separate certificate. Learned read coefficients, optimizer-state updates, and floating-point projection error require separate analysis. [Single-step projected-read proof](../projected_read_drift/README.md) · [Moving-read drift proof](../moving_read_drift/README.md)

## Verification

Lean 4.23.0 verified twelve theorems with warnings treated as errors. The audit contains only standard axioms. The rebuild also verifies and recompiles the two pinned source dependencies. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/scheduled_projected_read/check.sh "$mathlib" "$lean" "$lake"
```
