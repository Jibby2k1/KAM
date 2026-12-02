# E451 MASH-QA fixed-inventory evidence ranking

This package uses the frozen E450 source receipt and the original E419 E5 numerical interface. It fits the same rank-16 residual, position-bin null and query-blind control as E441 with five fresh seeds. It also evaluates stock cosine, original-question/sentence BM25, and the strong hybrid selected on the original train-derived tuning role. The train assignment keeps source components disjoint between roles. The owner handoff may cap the eligible endpoint list inside either train role. The scorer uses the actual sealed counts.

The primary role is the entire literal archive `_test` cohort of 411 qualified twins and 822 endpoints. The 401 literal `_val` twins remain separate verification. Use the literal filenames because the archive and publisher paper report different validation/test counts. These source document components have the dependencies defined by E448. The scope is sentence retrieval according to the mapped source annotations.

## Generated verification

Use Python 3.11, NumPy and PyTorch. The generated package requires no corpus, token model or device downloads. For GPU operation expose one device and set `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Fit and rank use the same device type.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
shasum -a 256 -c E451_STAGE.sha256
python -B fixture_e451.py > generated-replay.json
cmp GENERATED_E451.safe.json generated-replay.json
```

## Execution

Use canonical absolute paths and fresh owner output folders. `E450_STAGE_SHA` is `4015af5045de2eee8d79b2be8f65030baeb723e2aa1dab1aeab5f2141c7095f1`. The `HANDOFF` file is the sealed E450 receipt. `STAGE_SHA` is the SHA-256 of `E451_STAGE.sha256`. Existing approved frozen E419 E5 source encodes the numeric E450 tokens. Keep source text and owner keys in their separate E450 role directories.

```sh
python -B lexical_e451.py --role "$ROLE" --handoff "$HANDOFF" \
  --e450-stage-sha256 "$E450_STAGE_SHA" --handoff-sha256 "$HANDOFF_SHA" \
  --blind "$E450_READER_FILE" --tokens "$TOKEN_DIR" --token-receipt-sha256 "$TOKEN_SHA" \
  --output "$LEXICAL_OUT"
```

Only fit and tuning use owner support. Fit writes the chosen settings and model weights, verifies the full fit-seed grid and prints the `selection.safe.json` hash. All named stages and role directories remain isolated.

```sh
python -B rank_e451.py fit --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA" \
  --e450-stage-sha256 "$E450_STAGE_SHA" --stage-sha256 "$STAGE_SHA" --output "$SELECTED" --device "$DEVICE" \
  --fit-tokens "$FIT_TOKENS" --fit-token-sha256 "$FIT_TOKEN_SHA" \
  --fit-features "$FIT_FEATURES" --fit-encoding-sha256 "$FIT_ENCODING_SHA" \
  --fit-lexical "$FIT_LEXICAL" --fit-lexical-sha256 "$FIT_LEXICAL_SHA" --fit-labels "$FIT_SUPPORT" \
  --tuning-tokens "$TUNE_TOKENS" --tuning-token-sha256 "$TUNE_TOKEN_SHA" \
  --tuning-features "$TUNE_FEATURES" --tuning-encoding-sha256 "$TUNE_ENCODING_SHA" \
  --tuning-lexical "$TUNE_LEXICAL" --tuning-lexical-sha256 "$TUNE_LEXICAL_SHA" --tuning-labels "$TUNE_SUPPORT"
```

Rank receives one role's numeric blind inputs after the common selected fit authenticates. `ROLE` is `official-development` or `official-test`. Supply no held label folder to rank. The command prints the `rank.safe.json` hash. The exact numerical rank arrays remain private.

```sh
python -B rank_e451.py rank --role "$ROLE" --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA" \
  --e450-stage-sha256 "$E450_STAGE_SHA" --stage-sha256 "$STAGE_SHA" --output "$RANK_OUT" --device "$DEVICE" \
  --selection "$SELECTED" --selection-sha256 "$SELECTION_SHA" \
  --target-tokens "$TOKEN_DIR" --target-token-sha256 "$TOKEN_SHA" \
  --target-features "$FEATURE_DIR" --target-encoding-sha256 "$ENCODING_SHA" \
  --target-lexical "$LEXICAL_DIR" --target-lexical-sha256 "$LEXICAL_SHA"
```

Owner grading loads the rank archive before opening E450 support, twin and source-strata files. Repeat for two separate role outputs. `HELD_SUPPORT` is the original support directory containing the private ordinal ledger and verification receipt. `HELD_TWINS` and `HELD_STRATA` are the two separate files from the twin directory. No merged grading mode is present.

```sh
python -B grade_e451.py --role "$ROLE" --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA" \
  --e450-stage-sha256 "$E450_STAGE_SHA" --stage-sha256 "$STAGE_SHA" --output "$AGGREGATE_OUT" \
  --selection "$SELECTED" --selection-sha256 "$SELECTION_SHA" \
  --rank "$RANK_OUT" --rank-sha256 "$RANK_SHA" --tokens "$TOKEN_DIR" \
  --labels "$HELD_SUPPORT" --twins "$HELD_TWINS" --strata "$HELD_STRATA"
```

The aggregate gives ordinary AP, recall and complete@3/5 and whole-twin strict, both-complete and joint metrics. The fixed union strata use the combined set of authored sentences. Their counts describe capacity for a shared shortlist. Completion by separate question-dependent shortlists can be possible on a higher-union component if both endpoint supports individually fit. Both classes and all endpoints remain in the main estimates. The test decision requires the preregistered strict improvement, paired seed stability and joint and ordinary top-five completion safeguards. GPU clocks from fit/rank describe application runtime only.
