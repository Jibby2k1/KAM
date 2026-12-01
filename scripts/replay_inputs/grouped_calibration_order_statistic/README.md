# Grouped split-calibration order statistic

Take \(n+1\) finite group scores and a one-indexed \(k\in\{1,\ldots,n\}\). Hold out one index and sort the remaining \(n\) scores in nondecreasing order. The held-out score strictly exceeds the \(k\)th other score exactly when at least \(k\) other scores are strictly lower. Sorting retains score multiplicity at different indices. Scores tied with the held-out value contribute zero to its strict-lower count. If every score is tied, there are no strict exceedances. [Lean source](GroupedCalibrationOrderStatistic.lean)

The checked count bound is at most \(n+1-k\) exceeding holdouts. With a uniform held-out index conditional on the fixed finite group scores, the exceedance fraction is at most \((n+1-k)/(n+1)\). Uniform assignment is the probability assumption. A split-conformal application must justify it at the group level. The extension reuses the existing inclusive-tie weak-rank bound. [Weak-rank source](../../../docs/research/CalibrationRank.lean)

For a nonempty family represented by its maximum score, the family score exceeds a threshold exactly when at least one member view exceeds it. The corresponding finite rank calculation treats each family as one unit, regardless of its number of views. The proved probability interpretation is marginal for that unit-level event under uniform holdout.

## Verification

Lean 4.23.0 independently compiled the new module and the pinned rank dependency with warnings treated as errors. The ten-theorem report uses only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/grouped_calibration_order_statistic/check.sh "$mathlib" "$lean" "$lake"
```
