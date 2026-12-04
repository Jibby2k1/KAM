# Replay the fixed-route WikiSQL donor test

The test reuses the original 48 development families and the three frozen full Flash fits. Its source overlay identifies exact gold edit spans fully inside the non-anchor evidence, and the three GPU fits run all ordered pairs of anonymous worlds over both answer orders. The owner reducer resolves the source worlds and answer labels from the previous development key after the three returned tapes have been committed. [Frozen protocol](PROTOCOL.md)

On HPG, use a fresh private stage directory with mode 700. Put `donor_source.py`, `donor_source.sbatch` and `PROTOCOL.md` under `code/wikisql_fixed_route_donor`. Include the prior public `source_geometry.py` in its sibling `code/wikisql_band_source_specificity` directory and seal these four files in `SOURCE.sha256`. The source wrapper reuses the original owner layout and the frozen stock source-geometry release.

```sh
sbatch "${HPG_CPU_ARGS[@]}" "$STAGE/code/wikisql_fixed_route_donor/donor_source.sbatch" \
  "$STAGE" "$SOURCE_SPECIFICITY_STAGE/geometry"
```

Record the digest of `overlay/donor-eligibility.safe.json` independently. The initial overlay has **48/48** eligible families. HPG source job `54094224` completed in four seconds and produced digest `4e2b10316d56d761df2d166a5753057d2eda7d89fbdd6e687df13b91698f79aa`. [Source-only aggregate](donor-eligibility.safe.json)

Stage the held-band public receipt at the root. Hash it with `run_donor_exchange.py`, `run_donor_exchange.sbatch` and `fixed_route_attention.py` under `GPU.sha256`. The native canary exercises eligible families at both source widths before the three full fixed fits. Use account UF-SPS for the full array so the owner script can independently validate its Slurm identities.

```sh
sbatch "${HPG_GPU_CANARY_ARGS[@]}" "$STAGE/code/wikisql_fixed_route_donor/run_donor_exchange.sbatch" \
  "$STAGE" canary "$OVERLAY_SHA"
sbatch "${HPG_GPU_FULL_ARGS[@]}" --array=0-2%2 --dependency="afterok:$CANARY_JOB" \
  "$STAGE/code/wikisql_fixed_route_donor/run_donor_exchange.sbatch" "$STAGE" full "$OVERLAY_SHA"
```

Stage `reduce_donor_metrics.py`, `reduce_donor_exchange.py` and `reduce_donor_exchange.sbatch` under `OWNER.sha256`. The reducer checks all three jobs and their raw task IDs before committing worker tapes, then verifies their anonymous margins against the old archive. The public output is `fixed-route-donor.safe.json`.

```sh
sbatch "${HPG_CPU_ARGS[@]}" --dependency="afterok:$FULL_JOB" \
  "$STAGE/code/wikisql_fixed_route_donor/reduce_donor_exchange.sbatch" "$STAGE" "$FULL_JOB" "$OVERLAY_SHA"
python3.11 -B fixture_donor_source.py
python3.11 -B fixture_fixed_route_attention.py
python3.11 -B fixture_reduce_donor_metrics.py
python3.11 -B fixture_reduce_donor_exchange.py
```

The generated attention fixture uses PyTorch BF16 grouped-query attention and checks exact prefix and self replay, fixed source values and the directional control. The generated owner fixture uses NumPy and tests archive fidelity, signed zero, treatment completeness, local dose census and role custody.
