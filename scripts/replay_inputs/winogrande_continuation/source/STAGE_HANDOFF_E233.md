# WinoGrande continuation calibration handoff

The 192 eligible calibration cases yielded exactly 384 literal candidate requests, all at width 64. The longest suffix has 11 tokens. Both options shared the exact suffix token list on all 192 cases. The independent CPU check reconstructed the entire token split instruction for all requests and read only the calibration reader. The continuation experiment uses the locked stage transport, one untouched checkpoint for calibration and all seven fixed checkpoints for held conditional on release. See [the prospective contract](PROSPECTIVE_E233.md).

## Cal-only serving

The launcher takes stage path, role, authenticated E191 model root, existing output parent, blinded wire, role-source receipt and that receipt’s SHA. Check the stage and inherited manifests using their attested digests. The role output path is named `run-<SLURM_JOB_ID>-<assignment index>`.

```sh
cd "$STAGE"
sha256sum -c E233_STAGE.sha256
sha256sum -c E233_PROTOCOL_PRECAL.sha256
sha256sum -c E191_READER_INPUTS.sha256
sbatch e233_score.sbatch "$STAGE" calibration "$PINNED_E191_MODEL_ROOT" \
  "$CAL_OUTPUT_PARENT" "$CAL_WIRE" "$CAL_ROLE_RECEIPT" "$CAL_ROLE_RECEIPT_SHA"
```

Use only the fixed owner-controlled run and authenticated terminal SHA for grading. The grader checks both candidate scores, exact source and model commitments, and all native/runtime guards before opening any labels. Its separate reader role imports only the exact qualified original archive plus the calibration join. The overall GPU memory and latency limits are generated admission checks.

```sh
python -B grade_e233.py --role calibration --source "$CAL_ROLE_RECEIPT" \
  --source-pin "$CAL_ROLE_RECEIPT_SHA" --terminal "$TERMINAL" "$TERMINAL_SHA" \
  --source-root "$QUALIFIED_PRIVATE_SOURCE" --archive "$OFFICIAL_ARCHIVE" \
  --output "$CAL_DECISION"
```

## Conditional held stage

Held materialization, scoring and grading each use a passing same-study calibration decision and its SHA, in the `--calibration-file` and `--calibration-pin` flags. The launcher takes these as two trailing arguments for held, with seven array indices assigned from the pinned checkpoint order. Keep the configured cluster GPU limits in the scheduler. Held grading accepts one `--terminal PATH SHA256` per matched arm and validates the full roster before reading its official labels. A materialization shape or token incompatibility writes counts for the entire role and creates no input wire. Failure reasons count the first structural issue per case.

The optional first-tie score matches original candidate order. Strict accuracy and binary NLL are invariant to exact candidate relabeling. GPU batch row permutations are checked on generated B8 inputs at every admitted physical width. A failed admission or repeat stops before a calibration verdict. Existing generated CPU checks exercise exact causal positions, independent scalar suffix NLL, label-free score seals, official label sidecar equality, tie rules and refusal to open a held role after failed competence.
