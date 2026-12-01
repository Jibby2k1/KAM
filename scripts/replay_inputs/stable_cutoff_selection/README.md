# Stable top-k by cutoff and ordinal

The finite input universe consists of unique original row ordinals. Order rows by descending score, breaking equal scores by ascending original ordinal. Let `H` be the number of rows strictly above an exact cutoff and `T` the number tied at it. Assume `H ≤ k ≤ H + T`.

The selector retains all strictly higher rows and exactly the earliest `k − H` cutoff ties. Lean verifies exact membership and size, including the exclusion of each lower-scoring row and each later cutoff tie. Every selected row strictly precedes every eligible excluded row in the tie-broken order. Any other exact selection of size `k` under that order is the same set. Sorting only the selected rows in that order returns the exact full stable-sort prefix. For equal scores throughout, the selected set is simply the prefix by original ordinal. [Lean source](StableCutoffSelection.lean)

The result uses exact comparisons and an exact cutoff count bracket. Implementations still need numerical comparison, cutoff and runtime validation. This proof addresses the cutoff construction, complementing the packed-key greedy result and the strict-score fast path. [Packed priority](../../../docs/research/RoutePriority.lean), [strict-score top-k](../../../docs/research/StrictTopKCertificate.lean)

## Verify

Eight public theorems compiled under Lean 4.23.0 with warnings treated as errors. The axiom audit contains only `propext`, `Classical.choice` and `Quot.sound`. [Axiom audit](lean-audit.txt)

```sh
proof=scripts/replay_inputs/stable_cutoff_selection/verify_lean.py
python3.11 -B "$proof"
python3.11 -B "$proof" --mathlib "$mathlib" --lake "$lake" --lean "$lean"
```

The default verifies the archived source fingerprint and axiom rows. The second command recompiles with the pinned Lean and Mathlib, then compares the fresh audit with the archive.
