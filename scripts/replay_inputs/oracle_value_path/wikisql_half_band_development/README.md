# Run the development screen of WikiSQL blocks 9–12 and 13–16

This screen follows the successful independent replication of blocks 9–16. It uses the original 48 development families and the original intervention geometry. Only the two fixed four-layer halves enter the selection. [Frozen screen](PROTOCOL.md) · [Independent full-band result](../../../../docs/research/WIKISQL_HELD_LAYER_BAND.md)

In a fresh owner-only HPG stage, bind `PROTOCOL.md`, `half_band.py`, `half_band.sbatch` and the exact `held-band-confirmation.safe.json` in `SOURCE.sha256`. Bind `reduce_halves.py` and `reduce_halves.sbatch` in `GRADER.sha256`. The native wrapper checks the pinned prior runtimes and uses the original development source, archive checkpoints and prior per-seed tapes. The held safe receipt supplies authorization. No held input, grade key or model prediction enters the new GPU stage.

```sh
sbatch "${HPG_GPU_ARGS[@]}" "$STAGE/half_band.sbatch" "$STAGE" canary
sbatch "${HPG_GPU_ARGS[@]}" --array=0-2%2 --dependency="afterok:$CANARY_JOB" \
  "$STAGE/half_band.sbatch" "$STAGE" full
sbatch "${HPG_CPU_ARGS[@]}" --dependency="afterok:$ARRAY_JOB" \
  "$STAGE/reduce_halves.sbatch" "$STAGE"
```

The canary checks the minimum and maximum development prompt widths. Each fit runs all seven existing reference arms first. The worker compares archived raw margin words, stock A/B logits and exact same-value replays before any of the eight half-band arms. It exports only its blinded tape. The owner reducer authenticates all new and original tapes before opening the development orientation and selecting at most one half. Export only `half-band-development.safe.json`.

```sh
python3.11 -B fixture_half_band.py
python3.11 -B fixture_reduce_halves.py
```

Set local `PYTHONPATH` to the earlier layer-band development, edge bundle and held source directories. The fixtures verify the 15 schedules at two generated widths, same-logit safeguards, all-reference gating and the four simultaneous comparisons.
