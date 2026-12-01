# Minimum shortlist for exact historical support

Fix a finite original record bank and a finite panel of typed key and inclusive issue-time cutoffs. Each query returns the greatest eligible row under an immutable total priority, or `None` when the bank contains no eligible row. A chronological priority orders first by issuer time and then by a fixed row ID for ties. Row identity remains distinct from its payload.

Let `required` collect the distinct nonempty reference winners over the locked queries. One shortlist drawn from the original bank preserves all support answers exactly when it contains `required`. Each answer must still be a row in the shortlist. Conversely, keeping an original winner preserves it under the same typed fields and priority, since a subset cannot add any better eligible row. It also preserves every absent answer. The required set is itself a valid shortlist and is the unique minimum by cardinality. An exact shared shortlist under cap `k` therefore exists exactly when `required.card ≤ k`.

A constructed two-key fixture checks 31,104 bank, query, and shortlist combinations by enumeration. It includes an earlier cutoff with no eligible record, an absent key, and equal issuer times with a fixed row-ID tie break. Its full panel needs four distinct records for support and three to preserve only numerical payloads. Both cutoffs on its stable-value key are numerically correct after dropping the newer support. The same distinction motivates the separate support and value metrics in the historical advisory panel. [Frozen NOAA reader panel](../nhc_issued_cutoff_reader_panel/README.md)

The bound counts original rows kept in one common shortlist before observing which locked query is asked. It assumes exact typed metadata and deterministic priority. A selector permitted to produce a different shortlist per query, an encoded state that reconstructs rows, and a numerical-payload query pose different capacity problems. The proof gives no guarantee that a learned scorer extracts the typed key or clock.

## Replay

Lean 4.23.0 with Mathlib commit `37df177aaa770670452312393d4e84aaad56e7b6` compiles 12 theorem declarations with warnings as errors. The reported dependencies are drawn from `propext`, `Classical.choice` and `Quot.sound`. [Source](TemporalCutoffShortlist.lean) · [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/temporal_cutoff_shortlist_lean/check.sh "$mathlib" "$lean" "$lake"
```
