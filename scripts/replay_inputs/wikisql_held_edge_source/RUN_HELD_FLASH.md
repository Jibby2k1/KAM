# Run the sealed held Flash worker

Use the indexed token and geometry sheets plus `handoff.safe.json` from the sealed owner release. Leave the separate world orientation sheet with the owner. The worker authenticates its input handoff and development aggregate before loading the model. It reuses the earlier RTX PRO 6000 inference environment, its three exact fitted adapters and the frozen Flash hook. [Registered held protocol](HELD_PROTOCOL.md) · [Worker](held_flash.py)

Copy `HELD_PROTOCOL.md`, the previously published `edge-bundle.safe.json` as `development-edge-bundle.safe.json`, and `held_flash.sbatch` into a fresh mode-0700 HPG run directory. Under its `replay/` directory retain the repository-relative locations of the following files. Seal those copies using a root-relative `SOURCE.sha256`.

- `scripts/replay_inputs/wikisql_held_edge_source/{held_flash.py,materialize_held.py,qualify_held.py}`
- `scripts/replay_inputs/oracle_value_path/wikisql_fallback/{qualify.py,reservations.py,verify.py,native_layout.py,short_layout.py,strict_short_layout.py}`
- `scripts/replay_inputs/wikisql_structured_source/{SOURCE_LOCK.json,qualify_e641.py}`
- `scripts/replay_inputs/oracle_value_path/wikisql_circuit_geometry/preoption_boundary.py`
- `scripts/replay_inputs/oracle_value_path/wikisql_edge_bundle/edge_read.py`

The scheduler wrapper also checks the original HPG source manifests for the edge, pre-option, compact and prior runtime stages. With the chosen non-Bala RTX PRO 6000 resource flags in the `HPG_GPU_ARGS` shell array, submit the two-width smoke job first.

```sh
sbatch "${HPG_GPU_ARGS[@]}" "$STAGE/held_flash.sbatch" \
  "$STAGE" canary "$STAGE/handoff" "$HANDOFF_SHA256" "$PROTOCOL_SHA256"
```

Once the safe canary receipt confirms the exact stock and same-value checks, use the same RTX resource flags to queue the three fixed fits.

```sh
sbatch "${HPG_GPU_ARGS[@]}" --array=0-2 "$STAGE/held_flash.sbatch" \
  "$STAGE" full "$STAGE/handoff" "$HANDOFF_SHA256" "$PROTOCOL_SHA256"
```

Every fit first gathers unhooked Flash A/B projections for all 48 cases and three anonymous worlds. Each call uses the original `(2, case_width)` mirror batch. In a separate hooked pass, the worker matches every stock A/B logit word and the raw `logit(B) − logit(A)` margins against that clean reference. It also verifies all 32 native same-value operations for all three worlds of the first case. The two canary cases are chosen by the smallest and largest sealed width, and their receipt contains only technical flags. Both private full tapes are sealed together under `held-flash-SEED/`. The clean stock tape stores indexed worlds as two-margin arrays. The intervention tape stores the four raw margin arrays and three layer audit sequences per anonymous world. No worker reads roles, expected answers or oriented metrics. [Owner-only stock gate and reduction](HELD_PROTOCOL.md#frozen-decisions)

```sh
python3.11 -B fixture_held_flash.py
bash -n held_flash.sbatch
```

The local fixture uses only invented token batches. It checks that the stock pass runs first without the hook, the same-value replay covers every world of the first case, same-margin changes to the A/B logit words fail, and the paired private tapes are sealed atomically. Native CUDA behavior remains the scope of the HPG smoke job.

## Release the aggregate in owner custody

After all three GPU jobs have succeeded, hash the three intervention tapes into `held-score-receipts.sha256` with paths relative to the held stage. Prepare an owner-only copy of the exact handoff in a separate location and add its authenticated orientation sheet there. Keep the GPU handoff directory unchanged. The paired stock reference is already hash-bound by each intervention tape. Copy the frozen `HELD_PROTOCOL.md` beside `replay/scripts/replay_inputs/wikisql_held_edge_source/reduce_held_edge.py` for the grader’s independent protocol pin. Include that copy, `held_grade.sbatch` and the reducer in `GRADER.sha256`.

```sh
sbatch "${HPG_CPU_ARGS[@]}" "$STAGE/held_grade.sbatch" \
  "$STAGE" "$OWNER_HANDOFF" "$HANDOFF_SHA256" "$WORKER_RECEIPTS_SHA256"
```

The [owner reducer](reduce_held_edge.py) verifies the worker identities and mirrored stock margins before loading the orientation. The registered stock competence decision precedes effect estimation. Report the `held-flash-edge.safe.json` aggregate. The [generated owner fixture](fixture_reduce_held_edge.py) covers the stock-only stop and pre-orientation rejection of altered worker tapes.
