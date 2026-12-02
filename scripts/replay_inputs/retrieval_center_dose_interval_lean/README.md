# Exact dose interval for a shared key-score subtraction

Let `s(k)` be a frozen score and `c(k)` the fixed common field. The corrected score is `s(k)−α c(k)`. The margin for winner `a` over loser `b` is `s(a)−s(b)+α(c(b)−c(a))`. This applies to both directions of a retrieval twin using the same `c`. The two margin changes cancel in their sum.

A positive slope gives a lower threshold and a negative slope an upper threshold at `−intercept/slope`. Strict comparisons exclude equality. An earlier source ordinal may keep a stable comparison under equality. A later one needs a strict win. A zero slope leaves the exact intercept and its equality rule in force at every dose. A failing constant constraint empties the roster.

For finite constraints under `0 ≤ α ≤ 1`, take the largest lower endpoint and the smallest upper endpoint. An extreme is open when any contributor tied at that extreme is strict. The feasible set is exactly the intersection of these bounds after constant checks. With different endpoints the midpoint is a witness. A single equal endpoint is feasible precisely when both sides allow equality. Keeping a particular stable top-k set reduces to every comparison of a selected and a discarded record. When that set originally contained all gold evidence, its preservation is sufficient for complete recall. A replacement of an irrelevant selected record may keep complete recall even after the fixed-set certificate fails.

## Exact generated example

The complete seven-key stock rows are `(80,−20,0,0,0,0,120)` and `(40,20,0,0,0,0,120)`. The common field is `(60,0,0,0,0,0,120)`. Original ordinals `0` and `1` are the respective exclusive positives. Ordinal `6` is shared gold. Lean proves that strict ranking with both original top-five sets holds exactly for `α∈(1/3,2/3]`. An independent rational arrangement verifier evaluates every endpoint and every open interval between exact score crossings. Allowing either stable shortlist to change expands joint strict/complete feasibility to `α∈(1/3,1)` for this example.

| Dose | Strict on both queries | Both original top-five sets | Both complete@5 |
|---|---|---|---|
| 0 | Fail | Preserved | Yes |
| 1/3 | Tie fails | Preserved | Yes |
| 1/2 | Pass | Preserved | Yes |
| 2/3 | Pass | Preserved by original-ordinal tie | Yes |
| 3/4 | Pass | Right set changes | Yes |
| 1 | Pass | Shared gold leaves both lists | No |

With arbitrary alternative complete sets, the dose region need not be one interval. The independent three-key fixture has top-two completeness on `[0,1/4]∪[3/4,1]`. Its gold score is zero. The two other scores are `α−1/4` and `3/4−α`, with the gold ordinal breaking ties first. This case is checked by exact rational arrangement, outside the formal fixed-set interval claim.

## Replay

Use Lean 4.23.0, built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.9 or newer. Run `./check.sh /path/to/mathlib /path/to/lean python3`. The replay audits all 19 Lean theorems with warnings as errors and checks independent rational arithmetic across 5,456 generated affine constraint rosters. It includes 288 feasible singleton rosters, empty sets, and exact score-crossing cells. The results concern exact arithmetic for fixed scores and reference sets. Finite-precision guarantees and held-label dose selection are outside the scope. The package uses no native inputs or model scores.
