# E051 · Signed layerwise interaction accounting

For a four-view state in one fixed real module, let `F(h) = h₁₁ + h₀₀ − h₁₀ − h₀₁`. The Lean definition gives `F` as a linear map. A fixed linear readout commutes with it and a shared affine readout cancels its offset. For a sequence of observed states evaluated in the same coordinates, the final signed interaction equals the initial interaction plus the sum of interactions in successive increments. The telescope holds on every finite ordered segment, including an empty segment. When the reported output is a fixed pairwise logit margin, arbitrary common logit shifts may vary independently by stage and view without changing any individual increment in that margin. The fixed output coordinates and fixed label pair are part of the statement.

The decomposition is for signed vectors or linear margins. Norms generally do not telescope. An increment can cancel an arbitrarily large earlier interaction. An invertible common basis change preserves exact zero and all outputs with a compensated readout. A nonzero scalar contrast can have any positive magnitude after such rescaling, with all four final outputs held exactly fixed. A numerical depth-crossing threshold therefore describes the registered representation and scale.

The exact witnesses distinguish an interaction from an output benefit. Any prescribed scalar interaction can coexist with any gain in view 11 compared with view 10. The single fixed square readout transforms the additive hidden quartet `(0, 1, 1, 2)` from contrast zero to contrast two. The same square readout gives joint gains `+1` and `−1` on two hidden quartets with identical contrast one. These results concern observed states and declared output comparisons. A counterfactual activation replacement and its resulting change in accuracy or likelihood are separate tests. Exact algebra does not certify BF16 arithmetic or the first causal layer in E214.

This package addresses sequential state and margin accounting. The related E047/E048 proofs concern the softmax loss and final-logit residual envelopes. No softmax or strict winner theorem is repeated here.

## Replay

Use Lean 4.23.0, the built Mathlib v4.23.0 checkout at commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.10 or later. The script verifies all file hashes, compiles with warnings as errors, compares an axiom audit for all eleven public theorems and reproduces the independent exact-rational fixtures. Only the standard Lean axioms `propext`, `Classical.choice` and `Quot.sound` are permitted. The source bundle excludes compiled caches.

```bash
sh check.sh /path/to/built/mathlib /path/to/lean /path/to/lake python3.11
```
