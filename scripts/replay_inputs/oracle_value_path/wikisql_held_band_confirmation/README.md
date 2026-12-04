# Run the independent WikiSQL band confirmation

The [single-band prospect](CONFIRMATION_PROTOCOL.md) locks blocks 9–16 after the development comparison. The owner source replays the full historical closure, reserves 123 inspected original components and qualifies 48 additional table families. There are zero exact prior-family crossings in the final roster. The source scripts keep world orientation separate. [Source result](../../wikisql_held_edge_source/qualification-band-confirmation.safe.json) · [Prefix result](../../wikisql_held_edge_source/band-prefix-reservation.safe.json) · [Original source and owner replay](../../wikisql_held_edge_source/README.md)

Use the pinned [confirmation qualifier](../../wikisql_held_edge_source/confirm_source.py) with the original historical arguments, the original archive and tokenizer, the new prospect, the positive development safe receipt, the old-prefix capsule and its independently saved manifest digest, and a fresh 32-byte owner key. A successful release writes `handoff/qualification.safe.json`, `handoff/handoff.safe.json` and two blinded sheets under `handoff/worker/`. Keep the grading sheet under `handoff/owner/` in owner custody. The model has no need for the original archive or the prior prefix capsule.

Copy `CONFIRMATION_PROTOCOL.md`, `held_band.py`, `held_band.sbatch`, the [new qualifier](../../wikisql_held_edge_source/confirm_source.py) and [old-prefix helper](../../wikisql_held_edge_source/reserve_held_prefix.py) into a fresh owner-only HPG stage. Include the prior positive `layer-band-development.safe.json` and the worker-only handoff files and bind everything in `SOURCE.sha256`. The wrapper authenticates inherited HPG runtime stages. Submit the two-width canary on the registered RTX PRO 6000, then the three fixed fits with an `afterok` dependency on the canary.

```sh
sbatch "${HPG_GPU_ARGS[@]}" "$STAGE/held_band.sbatch" "$STAGE" canary "$HANDOFF_SHA" "$PREFIX_MANIFEST_SHA"
sbatch "${HPG_GPU_ARGS[@]}" --array=0-2%2 --dependency="afterok:$CANARY_JOB" \
  "$STAGE/held_band.sbatch" "$STAGE" full "$HANDOFF_SHA" "$PREFIX_MANIFEST_SHA"
```

Each fit seals `stock.private.json`, `all-layer.private.json` and `band.private.json` under its `held-band-SEED` directory. After all fits finish, record all nine hashes in root-relative `score-pages.sha256` and independently record that file's digest. Copy the handoff into a new owner-only location and add the locked orientation there. Stage `reduce_confirmation.py` and `grade_confirmation.sbatch` under `GRADER.sha256`.

```sh
sbatch "${HPG_CPU_ARGS[@]}" "$STAGE/grade_confirmation.sbatch" \
  "$STAGE" "$OWNER_HANDOFF" "$HANDOFF_SHA" "$PREFIX_MANIFEST_SHA" "$SCORE_PAGE_MANIFEST_SHA"
```

The owner reduction verifies every file commitment before opening answer orientation. It opens stock, all-layer control and band outcomes in that order, stopping at the first failed gate. Export only `held-band-confirmation.safe.json`. The four generated fixtures cover prior reservation, fresh materialization, native schedules and gated grading without real source rows.
