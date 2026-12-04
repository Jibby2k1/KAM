# Replay the independent WikiSQL half-band comparison

The development screen selected 9–12. This test repeats 9–16 alongside the narrow band on 48 additional publisher-test families. [Frozen protocol](CONFIRMATION_PROTOCOL.md)

The source owner runs `half_confirmation_source.py` with the original archive, tokenizer, historical reservation flags and original inspected-prefix capsule. Supply the positive original nomination, the half screen and the independent parent receipt, a fresh 32-byte owner key and a new output directory. The source program rebuilds the original graph and seals the entire partition. Its output separates worker inputs and exact receiver geometry from owner orientation. [Original qualification argument list and custody](../../wikisql_held_edge_source/README.md) · [Source-only receipt](qualification.safe.json)

In the HPG worker stage, preserve the `replay/scripts/replay_inputs` source layout. Include the worker, source admission code, prospect, first-party population and partition code, and the original three source modules. Include the inherited fallback qualifier, reservations, layout and verify modules, structured source parser, pre-option boundary and edge-read modules in their original relative directories. Pin these with the three public selection receipts, blinded handoff and `run_held_half.sbatch` in `SOURCE.sha256`.

```sh
sbatch "${HPG_GPU_CANARY_ARGS[@]}" "$STAGE/run_held_half.sbatch" "$STAGE" canary "$HANDOFF_SHA" "$PREFIX_SHA"
sbatch "${HPG_GPU_FULL_ARGS[@]}" --array=0-2%2 --dependency="afterok:$CANARY_JOB" \
  "$STAGE/run_held_half.sbatch" "$STAGE" full "$HANDOFF_SHA" "$PREFIX_SHA"
```

After the three full GPU fits finish, create `half-worker-pages.sha256` with the four root-relative page paths for each fixed seed and verify all 12 digests. Record the manifest hash independently. Copy the blinded handoff into a separate owner directory and add its exact original orientation there. Pin `grade_held_half.sbatch` and `reduce_held_half.py` in `OWNER.sha256`. The original worker handoff remains independently verifiable.

```sh
sbatch "${HPG_CPU_ARGS[@]}" "$STAGE/replay/scripts/replay_inputs/oracle_value_path/wikisql_held_half_confirmation/grade_held_half.sbatch" \
  "$STAGE" "$OWNER_HANDOFF" "$HANDOFF_SHA" "$PREFIX_SHA" "$PAGES_SHA" "$FULL_JOB"
```

The owner output is `held-half-confirmation.safe.json`. The generated fixtures verify the eleven BF16 replay schedules and the sequential grading gates, including closure of later bodies after an earlier failure.
