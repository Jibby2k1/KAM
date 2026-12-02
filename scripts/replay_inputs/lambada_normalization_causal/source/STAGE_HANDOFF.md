# E241 native late RMSNorm handoff

Extract the E241 source bundle into its own fresh path. The bundle contains only code, protocol, generated receipts, and immutable parent digests. Keep the sealed E225/E200 score directories and source role map outside the reader. Run the GPU and custody phases separately.

```sh
sha256sum -c E241_STAGE.sha256
sha256sum -c PRE_RUN_E241.sha256
sbatch "$e241/e241_blind_reader.sbatch" "$e241" "$e232v2" "$e225" "$e222" "$e214" \
  "$registered_model" "$exact_original_blind_wire" "$existing_private_output_parent" "$manifest_sha256"
```

The job uses one Joel RTX PRO 6000 for up to 25 minutes. Immutable E232 v2 source assets and the generated admission from job 53759745 are replayed before the bind. The reader has no role argument. In a fresh `e241-blind-<job-id>` directory, require the terminal status `blinded-sealed-awaiting-historical-parity` and a complete score seal. A pre-wire stop leaves the cohort closed. A native pooled precision or normalized movement stop saves only `numerical-stop.json` and terminal, with no private score file. Preserve diagnostic stops and leave the scorer inactive.

```sh
sbatch "$e241/e241_custody_grade.sbatch" "$e241" "$e232v2" "$e225" "$e222" "$e214" \
  "$sealed_e241_run" "$original_sealed_e225_run" "$original_sealed_e200_run" "$e222_generated_admission" \
  "$separate_roles" "$fresh_safe_aggregate" "$score_seal_sha256" "$manifest_sha256"
```

Custody occurs on one CPU for up to six minutes. The grader authenticates both historical score seals, checks native tensor and movement gate receipts, compares 2,560 original scores to both historical sources and 4,096 late pre-arm scores to E225, and only then opens roles. Exact no-op counts use original raw float64 NLL bits plus greedy/token metrics. The result cites the fixed originally exposed 256 words, 283 target steps and single untouched model.

The local fixture verifies inherited E232 score and numeric equality, 58 exact early vocabulary comparisons under generated future mutation, independent receipt replay, the full planned 33-batch pooled audit geometry, negative thin-movement suppression of release, and negative historical parity blocking role access. It uses only generated samples and aggregate commitments.
