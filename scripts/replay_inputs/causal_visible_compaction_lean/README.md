# E044 exact causal compaction with retained positions

For a fixed key-visibility predicate, physically removing excluded rows and keeping the original positions preserves every visible output of every causal layer. Each layer reads a row’s absolute tag, its own state, and its ordered list of allowed visible predecessor states. The theorem permits extra layer-specific admissibility rules that depend on the original positions. The retained sequence uses the same predicate throughout the comparison.

Let `C` retain the original visible rows in order, and let `P_q` select the causal keys of a query at original position q. The first result proves `P_q(C(xs))` equals the full carrier’s masked predecessor list. Equality is of ordered lists of tagged states. A full masked layer and its physically compact counterpart therefore call the same kernel with identical arguments at each retained row. Induction gives equality at arbitrary finite depth. The module also checks arbitrary deterministic readouts of the retained list, direct original-tag lookup, and stable filtering of invalid padding. [Lean source](CausalVisibleCompaction.lean)

Tokenwise projections, normalization, residual updates and a KAM bank read scoped to the query’s own state fit the per-row function in the theorem. Softmax and a weighted value sum fit the same function because the query and ordered key/value states agree exactly. Original position IDs, including any rotary or relative inputs, must be reused. The checked counterexample starts with positions 0, 1, 2 and removes position 1. The exact causal relative lag from the final position to its leftmost key remains 2 in both carriers. Renumbering the compact rows changes the lag to 1. A mask that changes with states, a sequence-wide operation, or a query that needs an excluded row requires a new argument.

This result concerns exact inputs to the layer function. A physical width change can change the GPU kernel or reduction order. BF16 output parity, greedy decisions, allocation and latency require the separate native comparison. No timing or accuracy conclusion follows from this proof.

An independent generated exact-rational fixture checked 20 ragged cases with 522 padding slots, 320 matched layers, 10,480 ordered predecessor lists and 660 scored-position readouts. The 20 gapped cases each changed relative lag after renumbering. No native model or corpus was used. [Generated receipt](generated-witness.json)

Replay with Lean 4.23.0 and Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`. All ten theorems compile with warnings treated as errors. The axiom report contains only `propext`, `Classical.choice` and `Quot.sound`. The renumbering counterexample uses no axioms. [Axiom audit](lean-audit.txt)

```bash
./check.sh "$MATHLIB_CHECKOUT" "$LEAN_EXECUTABLE" "$LAKE_EXECUTABLE"
```
