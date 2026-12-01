# Minimum retention for exact historical payloads

For one typed key, write the original searchable records as a finite chronological list of payloads. Every listed record has a payload and a distinct index. A cutoff is represented by how many original records are eligible at that point. A common shortlist keeps only original indices. The reader returns the payload at the greatest kept eligible index and returns `None` if there is no eligible retained index.

The unique minimum retaining exact payloads at every recorded cutoff contains the first record and every record whose payload differs from its immediate predecessor. If the record at a change were missing, the shortlist's answer would remain fixed across the two adjacent cutoffs, although the original answer changes. With all starts retained, the reader recovers each change and can carry the current value through unchanged rows. Every superset of the starts also preserves exact payloads. The number of starts is therefore the exact capacity threshold. Before the first eligible record and on an empty history, the reader returns `None`.

In a history `[a, b, a]` with `a ≠ b`, all three records are required. The recurrence after `b` needs a new start even though the catalog has only two distinct payloads. The independent Python audit enumerates 3,280 histories of widths zero through seven over three values and checks all 335,923 original-row subsets by direct latest-index lookup.

The scope is exact payload equality on every recorded cutoff of one ordered key with at most one newly eligible searchable row per index. This complements the [minimum support shortlist](../temporal_cutoff_shortlist_lean/README.md), which preserves exact row identity on an arbitrary finite query set. Eight original rows suffice for *all* payloads exactly when there are at most eight runs. A fractional accuracy target, a smaller set of requested cutoffs, and an encoded state with a different readout require separate analyses.

## Replay

Lean 4.23.0 with Mathlib commit `37df177aaa770670452312393d4e84aaad56e7b6` compiles 17 statements with warnings as errors. The audit reports only `propext`, `Classical.choice` and `Quot.sound`. [Source](TemporalPayloadRuns.lean) · [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/temporal_payload_runs_lean/check.sh "$mathlib" "$lean" "$lake"
```
