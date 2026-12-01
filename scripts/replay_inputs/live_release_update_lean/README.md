# Update a historical minimum using only changed neighbors

Choose a fixed total order of immutable source rows. At one knowledge time, the current prefix changes at a visible row exactly when its payload differs from the previous visible row’s payload, or when it is the first visible row. The union of all such witnesses determines the necessary original rows through the horizon. [Historical minimum proof](../live_payload_retention_lean/README.md)

When a publisher adds a batch, an existing row’s predecessor can change only if its new predecessor belongs to the arriving batch. Such an existing row is an immediate visible successor of a new row. Therefore the next required set can be computed after the whole batch becomes visible by checking each new row and its immediate visible successor. Each insertion has at most one successor. An unchanged predecessor leaves the existing prefix-change predicate unchanged. An unchanged current witness is already in the accumulated set.

Lean verifies the equality of the local update and the full scan, then lifts the equality to a list of release batches by induction. Since the accumulated sets agree after every prefix of the release sequence, the first witness times also agree. The theorem assumes a fixed order and visibility by addition. A cursor or index implementation must preserve those semantics, including atomic publication of coincident records. It also needs its own exactness and runtime checks. [C++ benchmark and independent checks](../live_payload_index/README.md)

Run `sh check.sh "$mathlib" "$lean" "$lake"` with Lean 4.23.0 and Mathlib v4.23.0. The audit covers twelve theorems compiled with warnings as errors. [Lean source](LiveReleaseUpdate.lean) · [Axiom audit](lean-audit.txt)
