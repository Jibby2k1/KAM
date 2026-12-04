# Project the frozen WikiSQL train singleton winners

`project_fixed_winners` consumes the same authenticated in-memory train tables, verbatim author questions, immutable read-only SQLite connection, and `source_graph.GraphResult` as the original phase-2 count. It binds the exact public capacity receipt SHA-256 `068c765b7105fff5d627f58676d8e4f76f54530368c8576648d87c56322f7cbe` and the source-only total of 143 primary-complete components. This helper neither issues roles nor accesses archive files, prior score files, native tokenizer state or any model.

```python
candidates = project_fixed_winners(
    raw_train_tables, raw_train_questions, immutable_connection, graph,
    capacity_bytes=published_capacity_bytes,
    transport=independently_verified_phase2_transport,
    programs=independently_verified_original_stage_program_hashes,
    worker_sha256=independently_verified_original_worker_hash,
)
```

Use the original phase-2 safe transport representation. It calls the five admitted member digests `admitted_member_seals`. The `programs` map and `worker_sha256` should come from exact authenticated stage files. The caller must verify the archive/member and immutable SQLite custody before giving them to this helper. The operator checks the supplied values against the published receipt, then binds the full owner graph digest and reconstructs its current table map and reservation set. The unchanged public census reproduces the original aggregate byte-for-byte before the helper can make a private candidate. A second pass through the same verified winner functions preserves the frozen E641 stronger-first and hash priority, and checks the complete prior endpoint counts and first-stop accounting. The existing `literal_pairs.characterize` runs on each already-frozen winner. A failed winner leaves its family out. There is no search for a replacement.

Each owner-only `ProjectedCandidate` has the exact original E641 table, including original ordered rows, header and types. `questions` contains the first verified author surfaces in their original endpoint order. `target_rows`, `predicate_cells`, `own_outputs`, and `typed_programs` follow that same order, and `selected_column` is shared. Return the original Decimal or text cell values directly to the token-geometry evaluator. The typed E641 programs contain no raw SQL and let the owner independently verify that selected-cell swaps preserve both WHERE result sets. `component` and the original E641 `priority` identify the frozen case owner-side. The exact-shell and whole-table uniqueness flags are unchanged from the existing census. Keep these programs, identifiers and flags outside native model inputs. Return order is the original deterministic winner traversal.

Run `fixture_fixed_winner_projection.py` with the original E641 code, singleton comparator and phase-2 source programs on `PYTHONPATH`. It exercises invented SQLite and source rows, an eligible alternate suppressed by the original failing winner, exact Decimal surfaces and original-case hashes, and failed parity before candidate construction. The published safe receipt can be checked by `authenticate_capacity` separately without any owner inputs.
