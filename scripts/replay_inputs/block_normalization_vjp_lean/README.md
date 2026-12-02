# Exact cross-block derivatives for clamped Euclidean normalization

This Lean package formalizes the normalization used in a matched optimization experiment. It uses exact real arithmetic and arbitrary finite block dimensions. The experiment's floor, $10^{-6}$, is one specialization of the nonnegative floor variable.

Keep the first block $f$ fixed and move the second block along $p+tu$. For a floor $\varepsilon$, write $r(t)=\sqrt{\|f\|^2+\|p+tu\|^2}$ and consider the probe $c/\max(r(t),\varepsilon)$. A first-block coordinate has $c=f_j$. A first-block cotangent $v$ gives $c=\langle v,f\rangle$.

- Above the floor the derivative at zero is $-c\langle p,u\rangle/r(0)^3$. The gradient contribution to the second block is $-cp/r(0)^3$. The proof contracts it against every direction $u$. Exchanging the blocks gives the other cross-gradient.
- Strictly below the floor, the denominator is locally constant and the cross-block derivative is zero, including at the all-zero feature.
- At a positive floor equal to $r(0)$, the right derivative uses $\max(\langle p,u\rangle,0)$ and the left uses $\min(\langle p,u\rangle,0)$. Both denominators are $\varepsilon^3$. The ordinary derivative fails to exist when $c\langle p,u\rangle\ne0$. Tangential motion has derivative zero.
- Decomposing the stock raw gradient into diagonal and cross terms gives two edits. Subtracting the cross term leaves the diagonal, and adding it doubles the cross term. This happens before norm matching. A detached surrogate preserves the original scalar value at the same state and injects the prescribed derivative.

The statements concern the real-valued feature map and the detached edit at a fixed state. Floating-point autograd at clamp equality and the optimizer trajectory have separate empirical checks.

## Replay

Use an already built Mathlib v4.23.0 checkout and Lean 4.23.0. Supply a Python interpreter at version 3.10 or above.

```sh
./check.sh /path/to/mathlib /path/to/lean /path/to/python3.11
```

The replay verifies Mathlib commit 37df177aaa770670452312393d4e84aaad56e7b6, all package hashes, and the original Lean compiler version. The proof and audit compile with warnings treated as errors. All 23 named theorems use only the standard axioms propext, Classical.choice and Quot.sound.

The generated fixture uses exact rational dual numbers at positive and negative time and independently brackets true nonlinear finite secants with certified rational square-root bounds. It checks 1,536 one-sided derivatives on 768 four-coordinate branch cases, 384 nonlinear secant enclosures and 256 other-block coordinate probes. Another 256 rows independently check the full, diagonal and edited VJPs, including the exact forward anchor. There are 245 generated boundary cases with different left and right derivatives, and 125 of the edited rows have nonzero cross terms. No model checkpoint, native data or benchmark output was used.
