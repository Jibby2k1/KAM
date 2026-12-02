# A shared score and shortlist for evidence twins

Let two questions use the same fixed inventory of distinct evidence identities. Their required evidence sets are `A` and `B`. The query-blind score assigns each inventory item one common value.

If `A \ B` and `B \ A` are both nonempty, a common strict score cannot rank each twin's exclusive evidence strictly above all of the other twin's exclusive evidence. Choose one item from each exclusive set. The two criteria require opposite strict comparisons on that same pair. When the support sets nest, the exclusive comparisons are vacuous. This strict obstruction concerns directional ranking of the exclusive records.

A shared shortlist only needs to contain both sets of required records. If both are subsets of the inventory, a common exact-width `k` list exists exactly when

    |A ∪ B| ≤ k ≤ |inventory|.

A constructive proof fills the union with arbitrary unused inventory items until it reaches size `k`. For a tie-free realization, shift each selected item's original ordinal upward by the inventory size and leave all other scores equal to their ordinals. The selected and omitted scores then occupy disjoint ranges. Every selected record strictly outscores every omitted record, and both ranges preserve the original within-range ordering.

The exact capacity can also be written `|A|+|B \ A|`. If `A` already fills all `k` slots, one required record exclusive to `B` makes simultaneous containment impossible. When there is room for the union, a common top-`k) method can recover both evidence sets even though its strict exclusive-ranking test must fail for at least one of the twins. These are statements about evidence identities and declared support sets on one fixed inventory. Native support qualification and model quality are separate measurements.

## Replay

Use Lean 4.23.0 and built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`.

    ./check.sh /path/to/mathlib /path/to/lean python3

The replay checks seven new theorems with warnings as errors and verifies the standard-axiom audit. An independent finite fixture enumerates every pair of subsets of inventories of sizes zero through five. It checks the exclusive-ranking obstruction using permutations and the top-`k` claims using set enumeration and a separate score-based sort. The package contains generated fixtures and proof source only.
