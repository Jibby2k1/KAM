# Convergence of a scalar product learner

Consider a positive target coefficient \(t^2\) and real factors \(a,b\). The loss is \(\tfrac12(ab-t^2)^2\), with simultaneous gradient descent and step size \(\eta\). Expanding the loss increment in each factor proves its exact first-order coefficient.

The equal initialization \(a=b=z\) remains equal at every step. Its scalar update is \(z^+=z+\eta z(t^2-z^2)\). The exact gap factors as

$$t-z^+=(t-z)\bigl(1-\eta z(t+z)\bigr).$$

For \(0<z_0\le t\), \(\eta>0\) and \(2\eta t^2\le1\), the trajectory remains in \([z_0,t]\). It converges to \(t\), with a gap at most \((1-\eta z_0t)^n(t-z_0)\). The separate upper growth bound \(z_n\le (1+\eta t^2)^nz_0\) limits early progress from a tiny initialization. With \(t=1\), \(\eta=1/8\) and \(z_0=2^{-20}\), the exact rational bound requires at least 112 updates before a factor can reach one half.

Zero initialization stays fixed. The opposed initialization \(a=-b=z\) remains opposed. Under the same step-size restriction it converges to zero for \(0\le z_0\le t\) while its product stays nonpositive. A general single-step identity also gives the exact evolution of \(a^2-b^2\).

These are statements about deterministic gradient descent on one scalar product. The KAM and dot experiments use coupled feature blocks and AdamW. The proof isolates what multiplicative parameterization can do under exact symmetry and identifies one route to slow growth. Whether that mechanism explains the fitted models requires a gradient intervention. [Factor diagnostic](../factor_training_diagnostics/README.md)

## Reproduction

Lean and Mathlib 4.23.0 verify 17 statements in [the proof](FactorProductConvergence.lean). The [axiom audit](lean-audit.txt) uses only standard axioms. The independent [rational fixture](exact-fixture.json) matches 1,331 first-variation and 1,200 trajectory cases.

```sh
./check.sh /path/to/built/mathlib /path/to/lean python3
```
