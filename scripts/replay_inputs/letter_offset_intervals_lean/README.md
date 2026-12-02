# Exact offset feasibility for mirrored binary choices

E352 applies one shared displayed-letter offset to two fixed logits whose original answer identities exchange under the second layout. Let d0 and d1 be the two displayed A-minus-B gaps. Subtract offset b from both. With displayed A winning exact ties, the original first answer wins in native order when b ≤ d0 and in mirror order when d1 < b. The pooled answer is first when d1 ≤ d0.

- Both corrected views equal the pooled answer precisely for b in (min(d0,d1), max(d0,d1)]. Strict agreement uses the open interval. Equal gaps give no agreement interval. Both views choose gold precisely when pooled does and the corrected offset is inside that interval. The per-row midpoint achieves that individual ceiling exactly.
- For any finite panel, every covered set can be preserved by moving right to the least upper endpoint among currently active intervals. Thus a maximum count is attained at an observed upper endpoint if there is at least one row. An empty panel has zero coverage. This applies to the subset of pooled-correct rows as a separately fixed panel.
- A single offset covers every row exactly when the largest lower endpoint is strictly less than the smallest upper endpoint. The interval between those extrema remains open on the left and closed on the right.
- Across consecutive endpoint events on a panel of proper intervals, the next coverage equals current coverage after adding starts and subtracting ends at the current endpoint. The count before the update is the count at that endpoint. If a donor offset might vary by a radius ε, exact agreement for every perturbation in [−ε,ε] requires the center to lie in (lower+ε, upper−ε] for each interval.

The source scores, mirrored label map, and displayed-A tie rule are assumptions. The proofs use exact real arithmetic and establish a fixed-panel feasibility bound. They do not assert that an optimal recipient offset is deployable from donor information, certify numerical model replay or infer a real-data dataset decision. The finite coverage theorem is about the capacity statistic. E352 registers donor-only deployment and an aggregate-only recipient capacity census. The E352 prospect used here has SHA-256 729df654a49f64542deb6b5abbb4dab74c22a536f809d82c9ba1c1a4cc8a267a.

## Replay

Use an existing built Mathlib checkout and Lean 4.23.0. The replay verifies Mathlib commit 37df177aaa770670452312393d4e84aaad56e7b6, hashes all source files, compiles both Lean modules with warnings as errors, and independently checks every reported axiom. The local compiler was Lean 4.23.0 commit 50aaf682e9b74ab92880292a25c68baa1cc81c87.

```sh
./check.sh /path/to/mathlib /path/to/lean
```

All 19 named theorems audit to at most propext, Classical.choice and Quot.sound. The independent generated Python fixture uses exact rational arithmetic. It checks 4,913 dyadic decision triples, 216 binary64 boundary triples, 798 interval panels using an exhaustive endpoint and open-cell oracle, and 19,652 radius checks. The touching-interval example gives two individually feasible rows and a shared-offset capacity of one. No native prompts, answer keys, scores, model data or project checkout edits were used.
