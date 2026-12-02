# E407 · Minimum padded B8 schedule

Consider one physical width and one family that needs an explicit padding mask. There are F full-width real rows and S short real rows. Every batch has eight physical slots and needs at least one short row. A genuinely short dummy may occupy any otherwise unused slot. Real rows may be regrouped freely within this family.

The exact minimum number of batches is

```text
max(ceil((F + S) / 8), ceil(F / 7)).
```

Every batch holds at most eight real rows and at most seven full-width rows, giving the two lower bounds. To achieve the maximum, assign up to seven full rows per batch, then fill remaining slots with short real rows. Fill any remaining positions with short dummies. Lean verifies each capacity, both exact real counts, the nonempty real occupancy of every minimal batch, and the impossibility of fewer batches. Eight full-width real rows in the padded family require two physical batches even when there are no short real rows.

The proof concerns packing within one family and width. It assumes rows can move without further ordering, grouping or slot constraints. Model comparisons must separately verify that preserving the mask family preserves the intended numerical reference.

## Replay

Use a built Mathlib v4.23.0 checkout at commit `37df177aaa770670452312393d4e84aaad56e7b6` with Lean 4.23.0.

```sh
./check.sh /path/to/mathlib /path/to/lean python3
```

The checker compiles and audits 14 named theorems with warnings as errors. Independent breadth-first search verifies all 2,025 small exact minima. An operational greedy fixture checks 17,153 generated packing instances, including both zero cases and schedules with no short real rows.
