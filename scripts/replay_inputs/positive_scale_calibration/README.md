# Positive scaling and binary margin calibration

For each binary decision, take the signed margin to be the gold logit minus the competing logit. Multiplying both logits by the same positive scalar multiplies this margin by that scalar. Its positive, negative, or tied status is preserved, so strict correctness of every view and strict all-view success are preserved. This applies to paired exact match when the pair requires every view to have a strictly positive margin. [Lean source](PositiveScaleCalibration.lean)

The logistic loss of a signed margin \(m\) at scale \(s\) is \(\log(1+\exp(-sm))\). Its sum and equal-weight mean on fixed finite margin panels are convex in the common scale and strictly convex when at least one panel margin is nonzero. The latter follows from positive curvature of scalar logistic loss and a strictly convex contribution from any nonzero margin. The formal scope is exact real arithmetic on fixed margins, with positive scales for decisions and a finite nonempty panel for the ordinary mean. [Logistic derivative source](../../../docs/research/FrozenHeadConvergence.lean)

A checked example uses two decisions. Signed margins \((\log 2,-\log 7)\) give one correct decision and mean loss \(\log(12)/2\). Margins \((-\log 2,-\log 2)\) give zero correct decisions and a lower mean loss of \(\log(9)/2\). All four margins are nonzero.

## Verification

Lean 4.23.0 compiles the new module and the pinned dependency with warnings treated as errors. All ten audited theorems use only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/positive_scale_calibration/check.sh "$mathlib" "$lean" "$lake"
```
