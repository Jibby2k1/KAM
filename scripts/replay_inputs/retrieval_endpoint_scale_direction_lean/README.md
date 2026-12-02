# Endpoint score scales and paired retrieval direction

Consider two query rows from a single checkpoint, scored independently on the same original key inventory. For each exclusive key comparison, let $a$ be the first query’s directed margin toward its own key and $b$ the corresponding second-query margin toward its own key. Scaling the rows independently by positive factors preserves all native order comparisons, exact ties, and any unchanged ordinal tie-break. Their common-bias oracle can still change. Given relative scale $r>0$, it can make both directed margins strictly positive for all comparisons exactly when $r a+b>0$ on all of them. The oracle may choose a different shared bias at each ratio. It uses both rows offline.

The exact positive ratio set is a single open interval with the following constraints.

- A zero $a$ requires $b>0$.
- A positive $a$ requires $r>-b/a$.
- A negative $a$ requires $r<-b/a$.

Take the maximum of zero and the lower cutoffs and the minimum of the upper cutoffs. An empty upper list leaves the interval unbounded. A valid zero guard and lower endpoint strictly below the upper endpoint are necessary and sufficient for some ratio to succeed. Exact equality at a cutoff fails. Over a fixed closed positive scale band, feasibility at both endpoints certifies every ratio inside.

The oracle succeeds for every positive scale ratio exactly when every oriented pair has $a\ge0$, $b\ge0$ and at least one strictly positive margin. This is also the condition for guaranteed success under **every** independent re-expression of the rows that preserves their ranks and exact ties. Without any cross-exclusive native ties it coincides with raw strict reversal. With ties, a single-sided tie and a strict opposite margin can still yield an ordinal-robust oracle success. A double tie cannot.

## Two comparisons with one shared key

Use original rows $(1,-2,0)$ and $(2,-1,0)$ on keys $a,b,rival$. Require both $a$ and $b$ before the rival in the first row and the opposite order in the second. The two directed margin pairs are $(1,-2)$ and $(-2,1)$. The first requirement succeeds above ratio $2$, and the second succeeds below ratio $1/2$. Each is feasible separately, while their conjunction is impossible at every positive ratio for these rows. Replacing the first row by $(3,-1/2,0)$ preserves its full ranks and ties and makes both requirements feasible at ratio $1$. Even the failure of all linear rescalings of a given pair can therefore depend on its cardinal scores.

## Verification scope

E454 `TwinSharedBias.lean` proves the unrestricted common bias criterion and supplies the exact parent theorem. Its source is included byte-for-byte. E494 `RetrievalFactorialScale.lean` studies relative units when mixing fields from different checkpoints. This package instead rescales query rows within one checkpoint to identify which paired oracle conclusions are invariant to query-local order information. The result concerns exact score arithmetic and strict old pair roles, without rounding, representation causality, learned calibration or native execution claims.

Lean 4.23.0 and Mathlib 4.23.0 at `37df177aaa770670452312393d4e84aaad56e7b6` verify all 21 new theorems with warnings treated as errors. The Python 3.10+ fixture independently recovers feasibility by ranking rational midpoint-corrected scores. It checks 800 generated score pairs and 5,530 exact breakpoints or open-cell representatives, and verifies the two fixed ratio bands, tie regimes, shared key and same-order alternate examples.

```sh
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3
```
