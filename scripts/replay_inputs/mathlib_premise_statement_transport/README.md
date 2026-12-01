# Statement-only Mathlib transport rehearsal

This two-file, source-qualification-only rehearsal uses the previously qualifying filter and determinant modules. It leaves the original three-file gate and exact subgroup miss unchanged. The 19 strict banks contain 14 filter targets and five determinant targets. All 171 declaration roles are disjoint, and no selected target proofs share a direct Mathlib theorem reference.

Two fresh Lean compiler invocations emitted byte-identical canonical kernel type strings. The renderer removes binder names and canonicalizes bound variables and declared universe parameters. It does not read theorem proof values. The visible artifact contains an opaque ID, one query statement and eight candidate statements. A separately committed private sidecar records the exact checked proof-use witness. Deterministic slot balancing gives each witness position two or three instances. No scoring is part of this artifact.

There are 170 distinct canonical strings for 171 declaration IDs. One bank repeats a control statement. The repeated string does not coincide with the witness or query. The readout therefore has 18 banks with eight unique candidate statements, alongside the complete 19-bank rehearsal. Both remain conditional on these two source files.

The [parent qualification package](../mathlib_premise_exact_assembly/) describes the source to dependency map, and its [prospective reader split](../mathlib_premise_exact_assembly/future_reader_split.md) governs any separate future model evaluation. A proof-use label indicates an occurrence in the archived checked proof. Executable applicability under an earlier-declaration environment is a separate endpoint.

To replay the dry materialization, reconstruct the parent proof reference metadata with the parent's sealed source checks and place the exact archived parent aggregate as `aggregate.json` in the parent scratch root. Keep the projection under `primary/private-proof-projection.jsonl`. The materializer checks these two hashes.

```sh
mathlib=/path/to/pinned/mathlib
toolchain_bin=/path/to/pinned/lean/bin
exact_capture=/path/to/exact-assembly-replay
work=/path/to/new/private/statement-transport
python3.11 -B materialize.py --repo "$mathlib" --toolchain-bin "$toolchain_bin" \
  --parent ../mathlib_direct_premise_source --exact ../mathlib_premise_exact_assembly \
  --source-projection "$exact_capture/primary/private-proof-projection.jsonl" --work "$work"
python3 -B collision_audit.py "$work" "$work/collision-aggregate.json"
```

Use the same SciPy version as the parent exact assembly. The reader and scorer artifacts remain private. The published files contain only lock and renderer code, aggregate counts and commitments.
