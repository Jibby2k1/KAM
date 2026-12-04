# Grouped inventory coupling in Lean

[GroupedInventoryCoupling.lean](GroupedInventoryCoupling.lean) verifies these finite real-arithmetic statements for one fixed query.

- Both marginal integrals agree on a lifted finite array. Uniform products provide a coupling for any two nonempty finite inventories, with no equality assumption on their cardinalities.
- A score-change envelope on positive-mass edges sandwiches the new exponential partition mass. Taking logarithms gives the exact group-logit envelope. Uniform masses recover the count-normalized score.
- The cutoff theorem can combine a different coupling for each source, including different types and sizes on both sides of each source. Strict margin separation certifies every selected-versus-excluded comparison. A separate endpoint construction proves that if a tested pair misses the strict gap, independently permitted group-score shifts can tie or reverse it.
- Old and new scalar writes agree with the corresponding lifted Gibbs ratios. A general real common-atom cost, free to depend on both old and new occurrences, has exactly the exponential-tilt representation with its proper normalizer.

The proofs assume the source grouping and coupling marginals are given. The cutoff guards exact score comparison in real arithmetic. The analytic [derivation](DERIVATION.md) gives the additional write-diameter and empirical-law bounds. Those bounds are outside this module.

Compile with Lean 4.23.0 and the existing Mathlib 4.23 build. The replay uses warnings as errors and compares the 12 recorded theorem dependencies exactly. Each lists only propositional extensionality, classical choice and quotient soundness.

```sh
sh check_coupling.sh /path/to/built/mathlib /absolute/path/to/lean
```
