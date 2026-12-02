# E441 MultiRC fixed-inventory retrieval

The stage fits and selects rankers using the two E437 publisher-training roles. Its rank process consumes only neutral numeric assessment cards. The owner stage joins ranks to support ordinals after checking all requested rank seals, complete candidate inventories and original-ordinal tie breaks. Official development and test are independent output scopes. The pooled result is descriptive. Official test qualified 79 whole components against the study floor of 80.

## Runtime and replay

Use Python 3.11, NumPy and PyTorch. The generated fixture uses a short CPU schedule and requires no downloads or dataset assets. Production fitting uses registered seed/cell/batch settings. Fit and rank must use the same device type. When using CUDA, expose one device and set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before Python starts. Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` for CPU replay. Every production path is an absolute canonical path. Use fresh output directories. The transfer package contains source, the registration and a generated receipt.

```sh
shasum -a 256 -c E441_STAGE.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B fixture_e441.py --output ./generated-replay.json
cmp GENERATED_E441.safe.json generated-replay.json
```

Set `STAGE_SHA` to the SHA-256 of `E441_STAGE.sha256`. Obtain separate approved E437, token and E5 encoding receipt hashes. Exact original texts and model embeddings enter only at the processes that need them. Use E437's original role directories and exact frozen E419 E5 encoding with no truncation or gold. Do not give held support or twin directories to the fitting or rank commands. The source handoff receipt itself has only aggregate shape and commitment hashes.

```sh
python -B lexical_e441.py --role "$ROLE" --handoff "$HANDOFF" \
  --handoff-sha256 "$HANDOFF_SHA" --blind "$BLIND_ROLE_FILE" \
  --tokens "$TOKEN_DIR" --token-receipt-sha256 "$TOKEN_SHA" --output "$LEXICAL_OUT"
```

Repeat lexical calculation for all four roles. Fit and select before running either assessment rank command. The fit command writes selected checkpoints privately and prints a selection receipt digest. Hold all role manifests and outputs under owner custody.

```sh
python -B rank_stage_e441.py fit --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA" \
  --stage-sha256 "$STAGE_SHA" --output "$SELECTED" --device "$DEVICE" \
  --fit-tokens "$FIT_TOKENS" --fit-token-sha256 "$FIT_TOKEN_SHA" \
  --fit-features "$FIT_FEATURES" --fit-encoding-sha256 "$FIT_ENCODING_SHA" \
  --fit-lexical "$FIT_LEXICAL" --fit-lexical-sha256 "$FIT_LEXICAL_SHA" --fit-labels "$FIT_SUPPORT" \
  --tuning-tokens "$TUNE_TOKENS" --tuning-token-sha256 "$TUNE_TOKEN_SHA" \
  --tuning-features "$TUNE_FEATURES" --tuning-encoding-sha256 "$TUNE_ENCODING_SHA" \
  --tuning-lexical "$TUNE_LEXICAL" --tuning-lexical-sha256 "$TUNE_LEXICAL_SHA" --tuning-labels "$TUNE_SUPPORT"

python -B rank_stage_e441.py rank --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA" \
  --stage-sha256 "$STAGE_SHA" --output "$RANK_OUT" --device "$DEVICE" \
  --role "$ROLE" --selection "$SELECTED" --selection-sha256 "$SELECTION_SHA" \
  --target-tokens "$TOKEN_DIR" --target-token-sha256 "$TOKEN_SHA" \
  --target-features "$FEATURE_DIR" --target-encoding-sha256 "$ENCODING_SHA" \
  --target-lexical "$LEXICAL_DIR" --target-lexical-sha256 "$LEXICAL_SHA"
```

Run grade separately with `--scope dev`, `--scope test`, and `--scope pooled`. Supply only the applicable roles for separate scopes. `--selection` takes the safe receipt file. Score seals and numerical archives reside in owner-only role folders. `--dev-labels` takes the original E437 support-role folder and `--dev-twins` takes the separate owner role-twin file. The corresponding test options follow the same convention.

```sh
python -B grade_e441.py --scope pooled --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA" \
  --stage-sha256 "$STAGE_SHA" --selection "$SELECTED/selection.safe.json" \
  --selection-sha256 "$SELECTION_SHA" --output "$AGGREGATE_OUT" \
  --dev-rank "$DEV_RANK" --dev-rank-sha256 "$DEV_RANK_SHA" --dev-tokens "$DEV_TOKENS" \
  --dev-labels "$DEV_SUPPORT" --dev-twins "$DEV_TWINS" \
  --test-rank "$TEST_RANK" --test-rank-sha256 "$TEST_RANK_SHA" --test-tokens "$TEST_TOKENS" \
  --test-labels "$TEST_SUPPORT" --test-twins "$TEST_TWINS"
```

Only `aggregate.safe.json` contains assessment metrics. The strict twin predicate requires that every exclusive support score exceed every opposing exclusive support score in both query directions. Ties fail that predicate. Ordinary ranked metrics use exact stored scores and the original candidate ordinal to resolve ties. Each bootstrap uses complete document components. The additional crossed interval resamples the five paired fits independently of a shared component draw. The practical check is descriptive under the source admission miss. The study measures authored support retrieval. It has no answer reader.
