# Overlapping group certificates for fixed-score capacity

E617 turns a certified weighted score deficit into a lower bound on failed whole-twin groups. E621 adds bounds within a disjoint partition and compares several partitions. Here each old certificate is a valid row on the **same** unknown failure set. Different rows can be combined even when they cover intersecting groups or the same full roster. Individual group signs and magnitude allowances are retained.

## Exact reusable inequality

Let `F` be the actual failed groups in one fixed geometry, floor and physical budget. Every admitted row has the form

```text
L_j ≤ Σ_{g∈F} U_jg.
```

In E617, `L_j` is a verified lower bound on the total deficit and `U_jg` is a signed upper allowance. A component outside a row's scope receives exact zero allowance. A verified E621 count becomes an incidence row with zero-one allowances and the registered integer count as its lower endpoint.

For nonnegative row weights `λ_j` and failure costs `c_g`, put `w_g=Σ_j λ_j U_jg`. Then

```text
Σ_{g∈F} c_g ≥ Σ_j λ_j L_j − Σ_g max(0,w_g−c_g).
```

To see clipping explicitly, write `x_g=1[g∈F]`. The cost minus the stated lower bound decomposes exactly into the sum of

```text
Σ_j λ_j(Σ_g U_jg x_g − L_j)
Σ_g (max(0,w_g−c_g) − x_g(w_g−c_g)).
```

Each term is nonnegative for any feasible `x∈[0,1]`. At equality positive-weight witness rows are tight. A strictly overloaded group has `x_g=1`, and a strictly underloaded group has `x_g=0`. These are the complementary-slackness conditions of the explicit fractional certificate. Selecting the weights by a numerical LP is optional. Any exact nonnegative trial weights give a sound lower bound even when the optimizer fails.

Unit costs give a cardinality lower bound by ceiling. With a uniform threshold `τ≥0`, the combination rules out at most r failures when `Σ_j λ_j L_j > rτ + Σ_g(w_g−τ)_+`. Minimizing the right side over τ gives the sum of the r largest positive loads, padded by zeros. This is E617's threshold logic applied to a combined witness. A threshold equality leaves that count unresolved by this row mix. Charged and omitted groups may be conditioned on by moving known signed allowances to the left side, then summing only remaining unknown costs.

This is an exact dual bound for the necessary fractional constraints. Optimizing it describes their LP relaxation in finite dimensions under standard feasibility assumptions. The integer optimum of the same certificate system can be higher. Neither optimum guarantees the existence of one score matrix realizing an arbitrary feasible failure set. A constructive matrix gives the separate upper witness.

## Exact generated examples

All directions below have unit norm and use one common query orthogonal to the key contrasts. The identity score is zero. A single shared residual of Frobenius norm at most 1 acts through its row at that query, so any unit-ball row used as an upper witness is realizable.

| Original witnesses | Basic certified count | Refined certified count | Exact minimum failures |
| --- | ---: | ---: | ---: |
| Three pair obstructions on three groups | Best disjoint count 1 | Half weight per pair and round gives 2 | 2 |
| Two cap rows on the same four groups | Each incidence count 1 | Mix the signed cap rows before clipping, round 3/2 to 2 | 2 |
| All ten pair obstructions on five groups | First fractional optimum 5/2, round to 3 | Round each triangle onto its three groups, then mix ten triangle rows to 10/3 and round to 4 | 4 |

The four-group example takes ±e₁ and ±e₂ with margin floor 3/5. The two native-style trials use weights (1,1,1/10,1/10) and its block swap. Both combined contrasts cancel exactly. Each row alone only gives one failure, and every single group can succeed. Mixing with weights 25/44 certifies two. The shared row (7/10,7/10) attains exactly two failures.

For the five-group example take the five standard axes at floor 3/4. Any two successes would violate the unit ball. All coordinates 1/2 are feasible for the edge-incidence LP with total cost 5/2. Rounded triangle rows validly rule that relaxed point out without reusing it as an integer witness. This is a small finite integer cutting-plane example. The fixture independently checks the rational caps, all integer upper witnesses, and 256 signed fractional gap decompositions. [Exact receipt](exact-fixture.json)

## Scope and replay

The Lean statements check the overlap inequality, its gap identity and tightness conditions, conversion to integral failure sets, threshold exclusion and recycling of a rounded incidence row on its union. E617 supplies the original score-to-deficit theorem and E621 supplies the proposed witness rows. This package proves a composition result and does not use owner data or evaluate a native failure count. [Prospective private replay design](PROSPECTIVE_REPLAY.md)

Use Lean 4.23.0, built Mathlib commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.11.

```sh
./check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3.11
```
