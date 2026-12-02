# E447 owner grade handoff

Use Python 3.11+ with NumPy, SymPy and tqdm. The author evaluator, tokenizer and tokenizer configuration are their original pinned files. The generated fixture checks the full owner-grade join, complete denominators, arithmetic contrasts, and rejection of rehashed invalid blind inputs before the owner key.

```sh
shasum -a 256 -c E447_OWNER_GRADE.sha256
python3 -B fixture_grade_e447.py --tokenizer-file "$TOKENIZER" --tokenizer-config "$TOKENIZER_CONFIG" \
  --author-code "$FINQA_EVALUATOR" | cmp - GENERATED_GRADE_E447.safe.json
```

The inference stage digest is `4bb84fe69cd8cc3e0b5597bccff32287159ad37cdfb4f7e6599f05f9ff9f2990`. Preflight and prediction receipt digests are the respective exact owner release pins. `MODEL_RECEIPT_SHA` identifies the already pinned original backbone bundle receipt. The original E434 qualification and released packet identities are baked into the authenticated owner stage. Prediction and blind/preflight inputs are private regular files at absolute canonical paths. The output must be new.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B grade_e447.py \
  --grade-stage-sha256 "$E447_OWNER_GRADE_STAGE_SHA" \
  --inference-stage-sha256 4bb84fe69cd8cc3e0b5597bccff32287159ad37cdfb4f7e6599f05f9ff9f2990 \
  --qualification-safe "$E434_QUALIFICATION" --packet-safe "$E434_RELEASED_PACKET" \
  --blind-input "$E434_BLIND_INPUT" --owner-key "$E434_OWNER_KEY" \
  --tokenizer-file "$TOKENIZER" --tokenizer-config "$TOKENIZER_CONFIG" \
  --preflight-safe "$E447_PREFLIGHT" --preflight-sha256 "$E447_PREFLIGHT_SHA" \
  --prediction-safe "$E447_PREDICTION_RECEIPT" --prediction-safe-sha256 "$E447_PREDICTION_RECEIPT_SHA" \
  --predictions "$E447_PRIVATE_PREDICTIONS" --model-receipt-sha256 "$MODEL_RECEIPT_SHA" \
  --author-code "$FINQA_EVALUATOR" --output "$NEW_OWNER_AGGREGATE"
```

Optional exact arguments are `--reader-job-id` and `--grade-job-id`, and either both `--e429-source-safe` and `--e429-exposure` or neither. The latter pair enables the existing 21-case report-separated sensitivity. The program prints only the SHA-256 of the aggregate or a fixed error code.
