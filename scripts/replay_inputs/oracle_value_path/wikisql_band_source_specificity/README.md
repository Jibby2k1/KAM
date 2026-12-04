# Replay the WikiSQL anchor and background controls

This test uses the original 48 development layouts for blocks 9–16. The source phase freezes the eligible background positions. The unedited stock phase measures attention mass before any new interventions. These stages keep the held confirmation inputs separate. [Protocol](PROTOCOL.md) · [Distance derivation](../../../../docs/research/ATTENTION_SOURCE_MATCHING.md)

The stage starts in a fresh owner-only HPG directory. Put `layer-band-development.safe.json` at the root. Under `code/wikisql_band_source_specificity/`, place `PROTOCOL.md`, `source_geometry.py` and `source_geometry.sbatch`. Preserve the relative locations of all eight `SOURCE_CODE_PINS` modules under `code/` and bind the copied versions and development receipt in `SOURCE.sha256`. The wrapper reads the verified prior layout, boundary and tokenizer on HPG. It does not load a model. Its release includes a safe geometry manifest and a private roster with the same anonymous IDs as the original worker wire.

```sh
sbatch "${HPG_CPU_ARGS[@]}" "$STAGE/code/wikisql_band_source_specificity/source_geometry.sbatch" "$STAGE"
```

After the source pass, independently record the SHA-256 of `geometry/source-geometry.safe.json`. Stage `stock_mass.py` and `stock_mass.sbatch` under `STOCK.sha256`. Native stock logits and archived margin words must replay exactly. The canary exercises the smallest and largest source widths. Then the three fixed fits read the stock profile for every registered group and return unchanged native logits. Group profiles stay private.

```sh
sbatch "${HPG_GPU_ARGS[@]}" "$STAGE/code/wikisql_band_source_specificity/stock_mass.sbatch" \
  "$STAGE" canary "$GEOMETRY_SHA"
sbatch "${HPG_GPU_ARGS[@]}" --array=0-2%2 --dependency="afterok:$CANARY_JOB" \
  "$STAGE/code/wikisql_band_source_specificity/stock_mass.sbatch" "$STAGE" full "$GEOMETRY_SHA"
```

Stage `select_mass_match.py` and `select_mass_match.sbatch` under `CHOOSER.sha256`. The CPU wrapper seals the three private stock tapes before choosing the optional comparator. The stock aggregate and source feasibility can be shared. The matched positions and exact per-family choices stay with the native worker.

```sh
sbatch "${HPG_CPU_ARGS[@]}" --dependency="afterok:$STOCK_JOB" \
  "$STAGE/code/wikisql_band_source_specificity/select_mass_match.sbatch" "$STAGE" "$GEOMETRY_SHA"
python3.11 -B fixture_source_geometry.py
python3.11 -B fixture_stock_mass.py
python3.11 -B fixture_select_mass_match.py
```

The fixtures cover exact top-eight assignments, the generated grouped-query mass calculation, pinned stock authority and match-limit behavior. Local fixture imports need the existing band development, edge bundle and held Flash directories on `PYTHONPATH`.

The [source result](SOURCE_RESULT.md) reports how many families have a fixed distance comparator. After the stock match is sealed, stage `edit_source.py` and `edit_source.sbatch` under `EDIT.sha256`. Launch the three edited fits with the geometry digest and the independent digest of `mass-selection/mass-match.safe.json`. Stage `reduce_specificity.py` and `reduce_specificity.sbatch` under `REDUCER.sha256`. The CPU wrapper seals all three raw tapes and then reads source orientation from the original development owner layout. The final aggregate keeps distance and mass cohorts and all failures visible.
