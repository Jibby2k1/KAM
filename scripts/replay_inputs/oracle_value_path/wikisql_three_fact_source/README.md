# Prepare the three-fact WikiSQL test

The frozen source scan qualifies **48 fresh families** from **184** inspected roots in its separate 384-root reserve. It considers 11,414 candidate donor pairs. Most failures come from exact token alignment. The accepted sources have zero recorded component overlap with the earlier held tests, development or the third half-band pool. Each source has three facts in all six option orders, plus a later same-answer edit. The two answer-changing worlds exchange cells within the same answer column while preserving each value's count. [Source protocol](SOURCE_PROTOCOL.md) · [Safe source qualification](qualification.safe.json)

The owner rebuilt the publisher identity graph and qualification with the same fresh owner key in a second run. The independent rebuild reproduced every committed worker and owner file byte for byte. The handoff SHA-256 is `ad5580c6439a00cdd72f7e376060f613b3ad8dc756fec1f1ab6eb1cd8a7e04c0`. The eligible prompts span 235–4,038 tokens. Source qualification precedes stock competence and any model intervention.

For source reproduction, run `qualify_triad.py` with the original archive, tokenizer, inspected-prefix capsule and historical reservations. Supply the independent family partition, its exact digest, a fresh 32-byte owner key and a new mode-0700 destination. The generated fixtures verify count-preserving SQLite worlds, exact choice slot and tokenizer parity, the one-family selection cap and the aggregate-only miss path. [Historical source arguments](../../wikisql_held_edge_source/README.md)

For the HPG stock check, preserve repository-relative paths under the worker's `replay/` directory. Include the source qualifier, population and layout modules, pinned protocol and three original held-source modules. The inherited parser dependencies include `wikisql_fallback/{qualify,reservations,native_layout,short_layout,strict_short_layout,verify}.py`, `wikisql_structured_source/qualify_e641.py`, `wikisql_circuit_geometry/preoption_boundary.py` and `wikisql_edge_bundle/edge_read.py`. Bind all code, the two anonymous sheets, public handoff receipts and development authority in `SOURCE.sha256`. Keep the owner orientation apart from the worker handoff. [Stock protocol](STOCK_PROTOCOL.md)

```sh
sbatch "${HPG_GPU_CANARY_ARGS[@]}" "$STAGE/run_triad_stock.sbatch" "$STAGE" canary "$HANDOFF_SHA"
sbatch "${HPG_GPU_FULL_ARGS[@]}" --array=0-2%2 --dependency="afterok:$CANARY_JOB" \
  "$STAGE/run_triad_stock.sbatch" "$STAGE" full "$HANDOFF_SHA"
```

After all three fits have completed, create `triad-stock-tapes.sha256` with the three exact `triad-stock-{seed}.private.json` names. Authenticate every file and independently record the manifest and canary digests. Copy the worker handoff into a separate owner stage and then add its exact private orientation file. Pin `reduce_triad_stock.py` and `grade_triad_stock.sbatch` in `OWNER.sha256`.

```sh
sbatch "${HPG_CPU_ARGS[@]}" "$STAGE/replay/scripts/replay_inputs/oracle_value_path/wikisql_three_fact_source/grade_triad_stock.sbatch" \
  "$STAGE" "$OWNER_HANDOFF" "$FULL_JOB" "$CANARY_SHA" "$TAPE_MANIFEST_SHA"
```

The owner result is `triad-stock.safe.json`. The method records support for all three facts and every option order before any donor intervention is considered.
