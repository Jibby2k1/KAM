# Coordinate and radial gates in rotary blocks

For fixed query and key content, coordinate SiLU before standard 2D rotary blocks preserves the dot-product score under any common position shift. This holds for a finite head with arbitrary block frequencies. The one-block score depends on the query angle minus the key angle. [Lean source](RotarySiLUOrder.lean)

Coordinate SiLU after rotation changes the score for the fixed query and key `(1, 1)` when both angles shift from zero to π. The two scores are positive, with an exact drop of `2 * (exp 1 - 1) / (exp 1 + 1)`. A radial gate `g(x₁² + x₂²) * x` commutes with rotation for any real scalar function `g`. Its post-rotation dot product retains only relative phase, scaled by two content-dependent factors.

The exact real result reuses the common-phase identity in [LearningDynamics.lean](../../../docs/research/LearningDynamics.lean) and the exact SiLU sum formula in [SiLUBinding.lean](../../../docs/research/SiLUBinding.lean). To realize the half-turn witness with discrete positions, the common position shift must produce a block angle of π.

All 12 new theorems and the two reused declarations were checked with Lean 4.23.0 and Mathlib v4.23.0. The axiom audit reports `propext`, `Classical.choice`, and `Quot.sound`. Recompile with the pinned Mathlib checkout, its cached dependencies, and the exact Lean and Lake binaries. The check writes temporary build artifacts outside the checkout. [Axiom audit](lean-audit.txt) · [Checksums](SHA256SUMS)

~~~sh
sh scripts/replay_inputs/rotary_silu_order/check.sh "$MATHLIB" "$LEAN" "$LAKE"
~~~
