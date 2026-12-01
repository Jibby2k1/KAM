# E043 · Exact target adjustment and sign stability for matched acquisition

E176 proposes adjusting each arm's old-domain retention loss `R` to a gain target `T` using `R* = R(G) − β̂(G−T)`. This package proves exact adjustment for affine retention curves when `β̂` is the true arm slope. The target-matched contrast is the corrected loss in arm A minus arm B. The E176 protocol that motivates the formula had SHA-256 `5ffd09345c62fae84248dfc4d33983af46c92fa14b73c69075ccc730baaed7c5`.

With local slope `β` and a supplied remainder bound `ε` satisfying `|R(G)−R(T)−β(G−T)| ≤ ε`, an arm's error is bounded by `|β−β̂|·|G−T|+ε`. The two arm budgets add to bound the adjusted contrast. Strict sign stability is guaranteed by this bound when the absolute true contrast strictly exceeds their sum. In the worst case, an error interval that reaches zero permits a tie. A quadratic Taylor remainder can serve as `ε` when its hypotheses hold separately. The proof takes the remainder bounds as assumptions.

The monotone exact example uses `(gain, old loss) = (t, 2t)` for A and `(4t, 3t)` for B. At time `T`, A incurs `2T` and B incurs `3T`, so A has lower old loss. At common target gain `T`, A incurs `2T` while B incurs `3T/4`, reversing that ordering. The second example gives both arms gain `.025` inside the E176 slope support `[.005,.025]`. Pair mismatch is exactly zero while each deviation from `.015` is `.010`, larger than the `.004` development tolerance. The arbitrary-radius theorem shows the basic geometry without protocol constants.

These results concern real-arithmetic curves and deterministic perturbation bounds. Empirical slope error, curvature, held equivalence, and sampling uncertainty remain quantities for the experiment to establish.

## Reproduce

Use a built Mathlib 4.23.0 checkout at commit `37df177aaa770670452312393d4e84aaad56e7b6`, Lean 4.23.0 and its matching Lake executable. Python 3 runs the independent exact-fraction checks. The script verifies the source manifest, recompiles both Lean files with warnings treated as errors, and matches all ten named axiom audits. The audit contains only the standard axioms `propext`, `Classical.choice`, and `Quot.sound`.

```sh
"$PACKAGE/check.sh" "$MATHLIB" "$LEAN" "$LAKE"
```
