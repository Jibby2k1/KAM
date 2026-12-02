# E190 crossover replay

The original E180 runtime and source manifest is preserved in `INHERITED_E180.sha256`. The new protocol is `CROSSOVER_PROTOCOL.md`. The bundle contains source and generated/count-only receipts. It does not contain the E180 blind wire, role map, private score rows, or checkpoint tensors.

Score with one Joel RTX PRO 6000 using the existing E180 blind wire path and approved registered Llama model root. The role map and private E180 score run remain outside the inference argument list.

```sh
sha256sum -c E190_STAGE.sha256
sha256sum -c INHERITED_E180.sha256
protocol=$(sha256sum CROSSOVER_PROTOCOL.md | cut -c1-64)
fixture=$(sha256sum crossover-fixture.json | cut -c1-64)
sbatch "$stage/e190_crossover.sbatch" "$stage" "$model" "$prior_e180_blind_wire" "$protocol" "$fixture"
```

After scoring is sealed, separately grade on the custody host. Use the original complete E180 private score folder and the E180 source-side role file. The original hash is fixed inside the grade source. The grader emits only counts and descriptive group-paired aggregates. A mismatch in any original full/local/diagonal row saves its aggregate size and stops before reading the role map.

```sh
python -B grade_crossover.py --new-run "$sealed_e190_run" --seal-sha "$e190_seal_sha" \
  --original-run "$sealed_e180_private_run" --roles "$original_e180_scorer_role_file" \
  --output "$new_aggregate"
```

CPU fixtures use Python 3.11, NumPy, PyTorch and Transformers, plus the pinned KAM source import paths. The tiny Llama canary uses both actual adapters. The independent grade fixture checks original diagonal mismatch detection, opposing role orientations, two effects per factor, interaction and the seed/source paired token-loss ratio through a direct loop.
