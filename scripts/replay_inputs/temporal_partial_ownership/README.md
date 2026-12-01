# Partial ownership across two cutoffs

At one cutoff, let \(D\) be the finite set of definite owners and \(U\) the disjoint set of admissible but unresolved owners. The model permits every completion \(C\) with \(D\subseteq C\subseteq D\cup U\), equivalently \(C=D\cup V\) for any \(V\subseteq U\). This assumes the upper set includes every admissible owner in the declared source scope. With a narrower candidate inventory, the conclusions are relative to that inventory. [Lean source](TemporalPartialOwnership.lean)

| Guaranteed in every completion | Exact condition |
| --- | --- |
| Absent | \(D\cup U=\varnothing\) |
| The same singleton owner \(x\) | \(D=\{x\}\) and \(U=\varnothing\) |
| At least two owners | \(\lvert D\rvert\ge2\) |

Both extremes are feasible. Ambiguity is possible exactly when \(|D\cup U|\ge2\), and its status is unresolved when \(|D|\le1\) and \(|D\cup U|\ge2\). For example, with no definite owner and one unresolved candidate, both absence and a singleton are possible. Even when ambiguity is guaranteed, individual owner identities may remain unresolved.

For two cutoffs, an exact named change from \(\{x\}\) to \(\{x,y\}\) with distinct \(x,y\) is guaranteed over all completion pairs precisely when those sets are definite and both unresolved sets are empty. The narrower claim that owner \(y\) was absent at the earlier cutoff and present at the later cutoff is guaranteed exactly when \(y\) is excluded from the earlier upper set and belongs to the later definite set. This can be verified even when total owner counts remain uncertain.

If the earlier definite set is \(\{x\}\), earlier \(y\) is unresolved, and the later definite set is \(\{x,y\}\), the two compatible earlier sets are \(\{x\}\) and \(\{x,y\}\). Both are subsets of the later set. They give a relative addition and an already-present alternative under the same observations. For a temporal source audit, earlier metadata that leaves the owner's membership undecided belongs on the unresolved side of this model. The certified events concern membership in the declared source at its two cutoffs.

## Verification

Lean 4.23.0 compiles this standalone module with warnings treated as errors. The twenty-theorem audit uses only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/temporal_partial_ownership/check.sh "$mathlib" "$lean" "$lake"
```
