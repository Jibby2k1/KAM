# E050 · Keep complete alias ownership in one evaluation role

Connect two owners when both appear under the same exact title. Every alias's listed owners share an owner component. A split preserves all alias ownership exactly when its owner assignments are constant on each connected component. If independent cases require distinct components, their number is bounded by the number of components. Many aliases can therefore provide only a few independently separated cases.

A shown bank returns the intersection of the archive ownership set with the bank. Restricting a bank can turn a globally ambiguous alias into a unique visible choice, or make an authentic title absent from that bank. The checked statements specify the supplied archive and bank. They make no claim about semantic coverage outside the archive. [Lean source](AliasWholeOwnerSplit.lean)

An independent enumeration checks 4,096 role assignments and 12,288 alias-and-bank conditions. The eight public statements compile with warnings as errors. The axiom report uses only standard axioms. [Exhaustive fixture](ownership-fixture.json) · [Axiom audit](lean-audit.txt)

```sh
./check.sh "$MATHLIB_CHECKOUT" "$LEAN_EXECUTABLE" "$LAKE_EXECUTABLE"
```
