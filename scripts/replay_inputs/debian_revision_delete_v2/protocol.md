# Typed put and delete replay

The adapter extends the pinned bounded revision codec at the write boundary. Each writer event carries an operation byte followed by the existing canonical typed frame. Opcode 1 carries a key and a present Version. Opcode 2 carries a key. The read side still takes a typed key and emits an exact Version or absence. Within the prospective materializer, the operation byte reaches only the writer. The retained state and query stay independent of event labels and source clocks.

The shared padded writer input is 256 bytes, with canonical zero padding after the variable-width event. At the illustrative package and Version caps of 96 and 128, the maximum unpadded Put is 228 bytes and Delete is 99. The package grammar and raw Version transport use the original codec's bounds and ASCII checks. Put reuses the original validated one-row store. Delete looks up the exact typed key and clears all 227 bytes of its row. An already absent key leaves the whole state byte-identical. A vacant row can serve the next insertion. Malformed writes and insertions into a full bank reject before mutation. These properties apply to one synchronous observed event at a time.

The five-view deck shares 99 prefill events, one view-specific existing-key operation, 32 suffix events, and one typed query. All reads and retained bytes are checked against an independent dictionary and both raw and padded replays. The four Put-only paths also compare every retained byte against the pinned v1 store. A common 131-slot budget uses 29,737 bytes. The generated boundary fills all 131 slots in the four observed-value views and 130 in the withheld view. The smaller 130-slot comparison records atomic failure for the four full states. Two-key and randomized mixed-write checks exercise absent deletes, same-package alternate scope, clearing and reuse, and failure with unchanged state. SHA-256 captures each variant's state before the intervention, directly after it, and after the common suffix.

The Lean file models optional values at exact keys and bounded byte-row clearing. A common suffix that never touches the selected key preserves the Put and Delete answers at that key. All other reads agree after either operation and any shared suffix. The concrete Python fixture checks frame validation, row clearing, and complete snapshot equality separately.

Run the generated replay from the repository root.

```sh
PYTHONPATH=scripts/replay_inputs/debian_revision_bounded_codec \
  python3.11 -B scripts/replay_inputs/debian_revision_delete_v2/replay_fit_development.py \
  "$MATERIALIZED_FIT_DEVELOPMENT" "$NEW_RECEIPT"
  python3.11 -B scripts/replay_inputs/debian_revision_delete_v2/verify_delete_adapter.py \
  --output fresh.json
```

The runner fingerprints the adapter, verifier, and v1 dependency, and reproduces the generated receipt. Natural admission and source qualification stay with the upstream materializer. The cap choice and model write/read budgets still require development locks before a fit.

## Replay the bounded codec on verified fit and development inputs

Run the signed-source replay with `--through materialization` to reproduce the canonical fit and development streams in fresh private scratch. Pass the directory containing the four stream files to `replay_fit_development.py` with a new output path. The runner checks each decompressed stream against the public materialization commitments before reading it.

```bash
PYTHONPATH=scripts/replay_inputs/debian_revision_bounded_codec   python3.11 -B scripts/replay_inputs/debian_revision_delete_v2/replay_fit_development.py   "$MATERIALIZED_FIT_DEVELOPMENT" "$NEW_RECEIPT"
```

The receipt commits to the converted binary event and query stream for each phase. State comparisons include every occupied row, zeroed vacancies, and the exact read for each signed view. Evaluation streams are outside this replay. [Codec proof](../../../docs/research/BoundedRevisionCodec.lean) · [Delete proof](../../../docs/research/PersistentRevisionDelete.lean)
