# When a key mask isolates a token across layers

Model a sequence layer by a set of predecessor indices for every output index. The layer is local if agreement at those predecessors implies agreement at its output. If every predecessor of a visible position is visible, then any changes outside the visible set leave all visible outputs unchanged. The result holds for each layer and for an arbitrary stack with different predecessor relations by depth.

A fixed global key mask meets the closure condition when every cross-token operation only reads visible keys and every pointwise path reads its own token. The latter accounts for visible residuals, per-token normalization and token-wise feedforward paths. Positions and external inputs are held fixed. The result concerns the stated structural locality and exact deterministic state maps. The kernel's finite-precision behavior and its implementation of masked attention need their own test.

Lean also checks a finite two-layer counterexample. The first layer copies a hidden token to a visible relay. The second layer obeys the key mask and reads the relay. A mutation of the hidden input can still change the readout, so masking only the final layer is insufficient.

Six Lean 4.23.0 declarations compile with Mathlib v4.23.0 and warnings as errors. The axiom audit reports only propositional extensionality for the two concrete counterexamples. [Statements and proofs](MaskedKeyIsolation.lean) · [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/masked_key_isolation/check.sh "$mathlib" "$lean" "$lake"
```
