# E503 exact ordinal attainability

Let `A` be the first query's exclusive keys and `B` the second query's exclusive keys. Numeric rank levels increase with scores. For score rows `s₁` and `s₂`, directional success means `s₁(a) − s₂(a) > s₁(b) − s₂(b)` for every `a ∈ A` and `b ∈ B`.

**Criterion.** Directional success is attainable by independent numeric reexpressions that preserve all original within-row ranks and exact ties precisely when no cross-class pair has both `r₁(a) ≤ r₁(b)` and `r₂(b) ≤ r₂(a)`. The criterion covers unoccupied rank levels, empty exclusive sets and overlaps. A key assigned to both sides produces a forbidden self-pair.

A forbidden pair's two weak inequalities survive every permitted reexpression, so the requested strict difference cannot hold for that pair. For sufficiency set the first row to `f₁(j) = j + 1`. Let `Mⱼ` be the maximum of zero and the `r₁(b) + 1` levels of second-exclusive keys with `r₂(b) ≤ j`. With highest allowed second rank `N`, take `f₂(j) = Mⱼ + (j + 1)/(N + 2)`. The prefix maximum is nondecreasing. Its added fraction is strictly increasing and in (0, 1). Each second-exclusive difference is negative. For a first-exclusive key, every contributing second-exclusive rank has strictly smaller first rank, so the prefix maximum stays below that key's first numeric level by at least one before the fractional term. Each first-exclusive difference is positive.

Lean verifies the explicit construction, the exact equivalence for arbitrary rank-preserving real score rows, and the equivalence when both reexpressions must be strictly increasing functions on their full finite rank ranges. It also verifies exact reconstruction of weak order, strict order, ties and any fixed stable tie-break, and factorization of any preserving score through its realized rank levels.

## Shared-rival witness and scope

In the E498 witness, the original rows on keys `a, b, rival` are `(1, −2, 0)` and `(2, −1, 0)`. Requiring both `a` and `b` on the first side and the rival on the second imposes incompatible positive scale ratios, strictly above 2 and strictly below 1/2. Keeping the second row and recoding the first as `(3, −1/2, 0)` preserves its complete order and satisfies both strict differences. The explicit prefix construction also succeeds, with signed differences `(1/4, 3/4, −1/2)`.

This is an existential ordinal certificate for fixed finite comparisons. The construction uses the second-exclusive membership, so it supplies no label-blind calibration or deployable scoring method. The distinction from E498 is the change from positive linear rescaling of fixed cardinal scores to arbitrary strictly increasing rank-level maps. The proof and fixtures use exact arithmetic. No native scores, models or hardware runs enter the package.

## Replay

Use Lean 4.23.0 and built Mathlib v4.23.0. The replay compiles with warnings treated as errors and checks all 16 theorem axiom reports. The independent Python fixture enumerates every interleaving of the two rank chains on 6,561 full two-by-two assignments and 4,096 empty, overlapping or disjoint-role assignments. It also checks sparse rank levels and the E498 example with exact fractions.

```sh
./check.sh /path/to/built/mathlib /path/to/lean python3
```
