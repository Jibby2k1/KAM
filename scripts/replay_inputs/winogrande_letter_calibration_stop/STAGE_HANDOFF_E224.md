# E224 calibration reader and sealed scoring handoff

The source qualification covers 192 train-L calibration examples and the complete 1,267-row official WinoGrande development split. It found 821 held clusters and zero selected cross-role connected components. The prospective analysis, prompt settings, source digests, exact historical seven-model roster and exact GAP offset transfer are fixed. Use [the published WinoGrande paper](https://ojs.aaai.org/index.php/AAAI/article/view/6399) for attribution.

## Reader submission

The stage reuses the exact E191 and E209 inference helpers and model identity manifests. Verify the stage and both inherited manifests before uploading or executing. Only the calibration role-source receipt and the calibration wire are needed by inference. The source receipt is aggregate. The wire stays under reader custody. The publisher archive, scorer join, offsets, and prior held role files are separate.

The isolated launcher arguments are source stage, role, the previously authenticated E191 model root, the existing output parent, private wire, role-source receipt, and exact receipt SHA-256. The calibration run uses one Joel RTX GPU with a 30-minute wall limit. It profiles generated shapes before admitting the native wire. It scores all 384 calibration views twice only where the registered per-width repeat applies.

```sh
cd "$STAGE"
sha256sum -c E224_SERVING_STAGE.sha256
sha256sum -c E191_READER_INPUTS.sha256
sha256sum -c E209_SCORE_HELPERS.sha256
sbatch e224_score.sbatch "$STAGE" calibration "$PINNED_E191_MODEL_ROOT" \
  "$CAL_OUTPUT_PARENT" "$CAL_WIRE" "$CAL_ROLE_RECEIPT" "$CAL_ROLE_RECEIPT_SHA"
```

The role result directory is named `calibration-<Slurm job ID>`. Authenticate terminal and score-seal SHA-256 from custody after completion. Offset fit accepts only the seven raw score files and their score/source/terminal seals. Run the scorer command as a separate operation after the exact completed offset hash is available. The scorer joins private source coordinates back to official archive rows and checks the original sidecar labels before calculating counts. Its output is aggregate.

```sh
python -B grade_e224.py fit --role calibration --run "$RUN" \
  --source "$CAL_ROLE_RECEIPT" --source-pin "$CAL_ROLE_RECEIPT_SHA" \
  --seal "$SCORE_SEAL_SHA" --terminal-pin "$TERMINAL_SHA" --output "$WINO_OFFSETS"

python -B grade_e224.py grade --role calibration --run "$RUN" \
  --source "$CAL_ROLE_RECEIPT" --source-pin "$CAL_ROLE_RECEIPT_SHA" \
  --seal "$SCORE_SEAL_SHA" --terminal-pin "$TERMINAL_SHA" --output "$CAL_DECISION" \
  --fitted "$WINO_OFFSETS" --fitted-pin "$WINO_OFFSETS_SHA" \
  --archive "$OFFICIAL_ARCHIVE" --source-root "$QUALIFIED_PRIVATE_ROOT"
```

Use the same pinned tokenizer and source qualification when a passing competence decision permits held preparation. The held prep and score runner each require `--offset-file`, `--offset-pin`, `--dev-decision`, and `--dev-pin`. The held launcher accepts those four values as positional arguments after the source receipt digest. The held grader also binds the same fit via `--fitted` and `--fitted-pin`. All 1,267 held cases remain in the planned analysis.

## CPU validation

The generated validations are in `generated-token-fixture.json`, `generated-b8-fixture.json`, and `generated-serving-fixture.json`. The first uses the byte-pinned tokenizer. The second tests absolute positions, left padding, masks, and final query location at 64 and 128. The third exercises the seven-score custody chain, raw and corrected signs and ties, stable NLL, size-weighted component bootstrap, and missing or invalid held release. It also exercises the generated sidecar equality and score tampering stops. No CPU fixture estimates actual GPU repeat fidelity or runtime.

The inference stage consumes only tokens and absolute context indices. Deployment latency needs a separate controlled one-shot and two-view comparison after the accuracy gates.
