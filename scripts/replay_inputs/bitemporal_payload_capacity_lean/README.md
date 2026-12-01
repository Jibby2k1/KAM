# Exact payload capacity with separate issue and arrival clocks

Consider one typed key. Its original records have distinct indices in total issue order. Each indexed row has a payload and an arrival time, which can be out of issue order. A query gives the size of the issue prefix and an independent integer knowledge cutoff. The reader selects the largest retained original index in that prefix whose arrival is no later than the knowledge cutoff. If no row is eligible, it returns `None`.

An index belongs in the required set exactly when there exists a knowledge cutoff on or after its arrival at which its payload differs from the complete previous-prefix answer. Absence is an answer for this comparison. Dropping a required row makes the shortlist give the same payload at the two adjacent issue prefixes for that witness cutoff, although the full lookup changes. Keeping all required rows suffices by induction on the issue prefix. A dropped row then either has yet to arrive or leaves the complete answer unchanged. The required set achieves the unique minimum cardinality, and every superset drawn from the originals also preserves exact lookup.

With nondecreasing arrival times, whenever the next row is eligible its immediate predecessor is also eligible. The required set becomes the first row plus every adjacent payload change, recovering the [one-clock capacity result](../temporal_payload_runs_lean/README.md). With reversed arrival order, two records having identical payloads can both be required. One query stops at the first issued row after that row arrives. Another includes both issue rows at a knowledge cutoff when only the later-issued row has arrived.

It suffices to look for a witness among the distinct source arrival times. At an arbitrary witness cutoff, replace it by the greatest arrival time no later than that cutoff. The eligibility flags and every prefix answer stay the same. Checking only a row's own arrival can miss a witness. A later-arriving predecessor can change the full previous-prefix answer after that point.

The proof covers exact payload equality for every issue prefix and knowledge cutoff, with original rows, known timestamps and a fixed latest-eligible reader. It addresses retention capacity alongside the existing revision-history proofs of search equivalence. Sparse query coverage, approximate matching and arbitrary encoded state pose separate problems.

## Replay

Lean 4.23.0 with Mathlib commit `37df177aaa770670452312393d4e84aaad56e7b6` compiles 21 statements with warnings as errors. The audit reports only `propext`, `Classical.choice` and `Quot.sound`. A direct latest-index oracle independently enumerates 9,331 histories and 271,453 retained subsets, with 1,023 monotone-arrival checks. It includes negative, equal and reversed arrivals, empty prefixes, and exact absence. [Source](BitemporalPayloadCapacity.lean) · [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/bitemporal_payload_capacity_lean/check.sh "$mathlib" "$lean" "$lake"
```
