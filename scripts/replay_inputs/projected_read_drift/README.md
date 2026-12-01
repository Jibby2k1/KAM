# Read drift under a protected subspace

Let \(S\) be an old-read subspace in a real inner-product space with an orthogonal projection, as in a finite-dimensional Euclidean parameter space. Let \(P_\perp\) project onto \(S^\perp\). For a fixed scalar read with coefficient vector \(a\), any update \(\delta\in S^\perp\) preserves every read in \(S\) exactly. For any unseen read, its residual change is \(\langle P_\perp a,\delta\rangle\). Its magnitude is bounded by \(\|P_\perp a\|\,\|\delta\|\). A finite sequence of protected updates obeys the same bound with its net displacement.

The norm-budget bound is sharp over all protected updates. For \(\|\delta\|\le\rho\), an update along the uncovered part of the assessed read achieves \(\rho\|P_\perp a\|\) when the uncovered part is nonzero. For a plain projected gradient update on another fixed read \(b\), the exact drift is \(-\eta r_b(w)\langle P_\perp a,P_\perp b\rangle\). The new read's own residual factor is \(1-\eta\|P_\perp b\|^2\). [Lean source](ProjectedReadDrift.lean)

These results apply to exact linear scalar readouts, fixed read targets and projection, and updates that actually belong to the orthogonal complement. Uncovered norms and rank for natural reads require measurement. Floating-point orthogonality, learned routing and optimizer-state updates need separate analysis. [Fixed-read and rank-one companion](../orthogonal_fixed_reads/README.md)

## Verification

Lean 4.23.0 and pinned Mathlib verified seven theorems with warnings as errors. The axiom report contains only `propext`, `Classical.choice` and `Quot.sound`. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/projected_read_drift/check.sh "$mathlib" "$lean" "$lake"
```
