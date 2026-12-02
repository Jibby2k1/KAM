# What an unmixed attention row can say about a swapped alias

Consider two presentations of the same query and candidate records. Keep the query row and each candidate row at the same position with the same local token. Swap two identifying aliases at separate context positions so that the correct candidate changes.

Before any mixing, a rowwise query map receives the same query token and positional metadata in both presentations. Each candidate key map receives the same local token and position as well. Applying any fixed comparison to those arguments yields the same restricted score table. A deterministic choice using only that table sees identical input and can solve at most one presentation. Even if other positions change the normalization denominator, the odds between any two positive candidate masses still depend only on those masses.

The proof also constructs the converse witness. A candidate key that already includes its context-resolved alias can use equality with the query's requested alias to put the correct candidate first in both presentations. This result applies to the stated score table. Other context rows may carry the alias, and later reads or layers can use them. The theorem places no bound on a reader with access to those signals.

## Verification

Lean and Mathlib 4.23.0 compile all **seven** public statements and the [axiom audit](lean-audit.txt) with warnings treated as errors. The independent [generated fixture](exact-fixture.json) enumerates varied query tokens, aliases, candidate values and position orders, then checks unchanged rowwise ranking and exact rational odds alongside the contextual-key witness.

```sh
./check.sh /path/to/built/mathlib /path/to/lean python3
```
