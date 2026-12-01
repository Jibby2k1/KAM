# Perturbation certificate for an anchor score

The pairwise margin of the local-anchor scorer is \(M=\langle q,A\rangle\langle k_+-k_-,B\rangle\). For an inner-product factor with original inputs \(x,y\) and additive errors \(e_x,e_y\), Lean verifies

\[
\left|\langle x+e_x,y+e_y\rangle-\langle x,y\rangle\right|
\le\|e_x\|\,\|y\|+\|x\|\,\|e_y\|+\|e_x\|\,\|e_y\|.
\]

Use \((q,A)\) for the first factor and \((k_+-k_-,B)\) for the second. The second factor uses the difference of key errors, \(e_+-e_-\). A shared additive key error cancels exactly, leaving only the contribution from the key anchor's own error. [Lean source](AnchorMarginStability.lean)

If each factor's error bound is strictly smaller than its original magnitude, each factor retains its strict sign and the product retains the original pairwise ranking. A one-dimensional example attains equality in the bound and changes a positive margin into a tie. These statements cover fixed vectors in real inner-product spaces and exact arithmetic. [Exact anchor and isometry result](../local_orientation_binding/README.md)

## Verification

Lean 4.23.0 compiled the three pinned modules with warnings treated as errors. The nine-theorem report uses only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/anchor_margin_stability/check.sh "$mathlib" "$lean" "$lake"
```
